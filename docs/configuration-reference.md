# Configuration field reference

[Customization handbook](customization.md) · [Configuration guide](configuration.md) · [Schema](../environment.schema.json)

Generated from schema definitions with `python -m work.build_config_reference`. Use `--check` to detect missing definitions or stale exports. Every declared field is listed, including each algorithm-specific variant.

A `<name>` component means a user-chosen key. Required status is relative to the containing object/variant, not a requirement to enable that optional feature. A schema default describes omission; it does not rewrite your JSON. A dash means no default is declared here: copy a complete supported preset and consult its feature guide for runtime behavior.

The Python validator also checks cross-field rules (map dimensions, population capacity, diet/body/actions, reproduction limits and model signatures). Passing a JSON editor's schema check alone is not sufficient. Physical values are abstract simulation units; time is measured in world steps.

## `config`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `terrain` | Optional map geometry, either an inline terrain map or a map_file reference. | variant | Optional; — |
| `schema_version` | Environment document schema version, not a package or checkpoint version. | value; exact: `1` | Required; — |
| `name` | Stable environment or map name; experiment folder names use the environment name. | string; pattern: `"^[a-zA-Z0-9_-]+$"` | Required; — |
| `description` | Human-readable purpose of this preset; does not affect physics. | string | Required; — |
| `seed` | Base seed for layout, controllers and reproducible run-seed generation; CLI overrides can replace it. | integer; min: `100`; max: `4294967295` | Required; — |
| `world` | Grid dimensions, boundary rule and maximum episode duration. | object | Required; — |
| `obstacles` | Blocking-cell generation or explicit coordinates. | object | Required; — |
| `resources` | Shared food patch placement, capacity and regrowth. | object | Required; — |
| `species` | Named species definitions at the root, species spawn-zone assignments under placement, or monitored species names under early_stopping; keys/names must match the environment. | object; min properties: `1` | Required; — |
| `brains` | Named controller templates; a template name is separate from its algorithm type. | object; min properties: `1` | Required; — |
| `experiment` | Run schedule, seeding, model chaining, metric cadence and checkpoint behavior. | object | Required; — |
| `recording` | Optional replay cadence, chunk format/compression and sampled brain diagnostics. | object | Optional; — |
| `placement` | Optional founder zones and boundary-biased resource placement for an enclosure. | object | Optional; — |
| `day_night` | Optional repeating sunlight cycle; omitted or disabled leaves static body values and lighting. | object | Optional; — |
| `scent_trails` | Optional anonymous ground-scent field. Traces persist after their maker leaves or dies, merge per cell/species/sex, and do not cross water or sealed obstacles. | object | Optional; — |
| `consequence_learning` | Species consequence knowledge enabled for fresh runs by default, with independent animal policies and explicit opt-outs. Captured legacy omission stays off. | object | Optional; — |
| `aquatic_resources` | Optional independent settings for resource patches on water cells. Omission preserves shared resource values and legacy plant appearance; placement counts remain in resources. | object | Optional; — |

## `config.terrain (oneOf variant 1)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `map_version` | Terrain map format version, independent of environment schema_version. | value; exact: `1` | Required; — |
| `name` | Stable environment or map name; experiment folder names use the environment name. | string; min length: `1` | Required; — |
| `width` | Grid width in cells; must match the map width when terrain is supplied. | integer; min: `3`; max: `256` | Required; — |
| `height` | Grid height in cells; must match the map height when terrain is supplied. | integer; min: `3`; max: `256` | Required; — |
| `rows` | Equal-width strings of terrain symbols, one per map row. | array; min items: `3`; max items: `256`; items: string; min length: `3`; max length: `256` | Required; — |
| `legend` | Map symbol definitions for elevation, blocking, water depth and flow. | object; min properties: `1`; key constraints: `{"pattern": "^[ -~]$"}` | Required; — |

## `config.terrain (oneOf variant 1).legend.<name>`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `elevation` | Absolute tile elevation used for climbing differences and rendering. | number; min: `0`; max: `100` | Optional; — |
| `blocked` | Whether this terrain symbol contributes a blocking obstacle. | boolean | Optional; — |
| `water_depth` | Water depth at this tile; zero means dry land. | number; min: `0`; max: `10` | Optional; — |
| `flow` | Water-current vector [dx, dy] in grid cells per step; fractional drift is retained. | array; min items: `2`; max items: `2`; items: number; min: `-4`; max: `4` | Optional; — |

## `config.terrain (oneOf variant 2)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `map_file` | Path to a terrain map JSON; relative paths resolve from the current working directory first, then bundled/project assets. | string; min length: `1` | Required; — |

## `config.world`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `width` | Grid width in cells; must match the map width when terrain is supplied. | integer; min: `3`; max: `256` | Required; — |
| `height` | Grid height in cells; must match the map height when terrain is supplied. | integer; min: `3`; max: `256` | Required; — |
| `boundary` | World boundary behavior; current worlds use closed edges. | value; exact: `"closed"` | Required; — |
| `max_steps` | Maximum simulation steps per episode, not wall-clock seconds. | integer; min: `1`; max: `10000000` | Required; — |

## `config.obstacles`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `generation` | Choose scattered random obstacle generation or an explicit obstacle list. | value; choices: `["scattered", "explicit"]` | Required; — |
| `occupied_fraction` | Fraction of world cells selected as scattered obstacles. | number; min: `0`; max: `0.8` | Required; — |
| `explicit_cells` | Obstacle coordinates as [x, y] pairs; used by explicit generation. | array; unique items: `true`; items: array; min items: `2`; max items: `2`; items: integer; min: `0`; max: `255` | Required; — |

## `config.resources`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `patch_count` | Number of resource patches placed in free eligible cells. | integer; min: `0`; max: `65536` | Required; — |
| `capacity_per_patch` | Maximum food quantity held by each patch. | number; min: `0.001` | Required; — |
| `initial_quantity_per_patch` | Starting food quantity in each patch; cannot exceed capacity. | number; min: `0` | Required; — |
| `growth_per_step` | Food quantity regenerated per patch per simulation step, capped by capacity. | number; min: `0` | Required; — |
| `aquatic_patch_count` | Number of the total patch_count allocated to water cells; remaining patches occupy dry cells. Cannot exceed patch_count or available water cells. | integer; min: `0`; max: `65536` | Optional; `0` |

## `config.species.<name>`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `locomotion` | Optional swimming, water exposure and elevation movement rules. | object | Optional; — |
| `display` | Optional stable species/sex colors for the viewer, separate from physics and brain signatures. | object | Optional; — |
| `initial_brains` | Optional female and male initial champion selectors resolved independently. | object | Optional; — |
| `champion_selection_by_sex` | Female/male champion criterion overrides within this exact species. | object | Optional; — |
| `initial_brain` | Species-wide champion selector used when a sex-specific initializer does not override it. | variant | Optional; — |
| `initial_population` | Number of founder animals of this species. | integer; min: `0`; max: `10000` | Required; — |
| `diet` | Legacy feeding category; omnivores require explicit feeding relationships. Explicit feeding permissions are authoritative. | value; choices: `["resource", "prey", "omnivore"]` | Required; — |
| `allowed_actions` | Ordered action names available to this species; order is part of saved-model compatibility. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "move_backward", "strafe_left", "strafe_right", "challenge"]` | Required; — |
| `body` | Physical energy, health, sight and diet-specific feeding/combat parameters. | variant | Required; — |
| `brain` | Key of the brain template used to initialize this species; each animal receives independent live state. | string | Required; — |
| `champion_selection` | Default criterion and scoring parameters used to curate this species' champions. | object | Optional; — |
| `learning_rate_multiplier` | Multiply the selected template learning rate for this species. | number; min: `0.01`; max: `10` | Optional; `1.0` |
| `rewards` | Coefficients converting physical events, energy costs and failed choices into learning feedback. | object | Required; — |
| `mutation` | Rare newborn-only weight perturbation settings; does not mutate the whole species. | object | Optional; — |
| `reproduction` | Same-species opposite-sex eligibility, consent window, maturity, cost and population limits. | object | Optional; — |
| `circadian` | Species-specific night multipliers, used only when the world day_night cycle is enabled. | object | Optional; — |
| `competition` | Same-species learned challenges; enabled in fresh runs by default. Explicit enabled:false disables contests; captured legacy absence remains disabled. | object | Optional; — |
| `spawn` | Optional placement of founders only; saved positions and newborn placement are unchanged. Adjacent pairing requires an even initial population. | object | Optional; — |
| `aging` | Core senescence for new experiments: private randomized onset and progressively increasing health loss, with no maximum-age cutoff or body/max-stat growth. Optional combat settings scale juvenile and senescent damage. Legacy captured configs without these controls retain their old physics. | object | Optional; — |
| `habitat` | Physical movement and lifecycle habitat. Omission preserves legacy land rules; all modes share occupancy and blocked walls. | object | Optional; — |
| `feeding` | Directed food permissions, explicit threats and food-specific intake/feedback. Learned action logits choose behavior; omission preserves legacy diets. | object | Optional; — |

## `config.species.<name>.locomotion`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `swim_min_health` | Minimum health required for active swimming under terrain rules. | number; min: `0` | Optional; — |
| `swim_energy_cost` | Additional energy effort for a swim action. | number; min: `0`; max: `100` | Optional; — |
| `water_energy_cost` | Additional energy charged for occupying water, scaled by depth. | number; min: `0`; max: `100` | Optional; — |
| `drowning_damage` | Depth-scaled health damage under the configured unsafe-water conditions. | number; min: `0`; max: `100` | Optional; — |
| `uphill_energy_cost` | Additional energy charged per positive elevation difference traversed. | number; min: `0`; max: `100` | Optional; — |
| `max_climb` | Maximum permitted positive elevation change for ordinary movement. | number; min: `0`; max: `100` | Optional; — |

## `config.species.<name>.display`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `color` | Female/base species color as a six-digit hex string. | string; pattern: `"^#[0-9A-Fa-f]{6}$"` | Optional; — |
| `male_color` | Male species color as a six-digit hex string; male body outlines remain a separate cue. | string; pattern: `"^#[0-9A-Fa-f]{6}$"` | Optional; — |

## `config.species.<name>.initial_brains`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `female` | Override for this species' female initialization or champion-selection group. | variant | Optional; — |
| `male` | Override for this species' male initialization or champion-selection group. | variant | Optional; — |

## `config.species.<name>.initial_brains.female (anyOf variant 2) (oneOf variant 1)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `path` | Path to archived champion metadata, not a replay or exact checkpoint file. | string; min length: `1` | Required; — |

## `config.species.<name>.initial_brains.female (anyOf variant 2) (oneOf variant 2)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `selection` | Shared-library selection strategy for the requested champion metric. | value; choices: `["best", "latest"]` | Required; — |
| `metric` | Champion ranking criterion to select from the requested library/archive context. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Required; — |

## `config.species.<name>.initial_brains.male (anyOf variant 2) (oneOf variant 1)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `path` | Path to archived champion metadata, not a replay or exact checkpoint file. | string; min length: `1` | Required; — |

## `config.species.<name>.initial_brains.male (anyOf variant 2) (oneOf variant 2)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `selection` | Shared-library selection strategy for the requested champion metric. | value; choices: `["best", "latest"]` | Required; — |
| `metric` | Champion ranking criterion to select from the requested library/archive context. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Required; — |

## `config.species.<name>.champion_selection_by_sex`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `female` | Override for this species' female initialization or champion-selection group. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Optional; — |
| `male` | Override for this species' male initialization or champion-selection group. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Optional; — |

## `config.species.<name>.initial_brain (oneOf variant 1)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `path` | Path to archived champion metadata, not a replay or exact checkpoint file. | string; min length: `1` | Required; — |

## `config.species.<name>.initial_brain (oneOf variant 2)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `selection` | Shared-library selection strategy for the requested champion metric. | value; choices: `["best", "latest"]` | Required; — |
| `metric` | Champion ranking criterion to select from the requested library/archive context. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Required; — |

## `config.species.<name>.body (oneOf variant 1)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial_energy` | Energy granted to a founder or newborn of this species. | number; min: `0` | Required; — |
| `max_energy` | Upper bound on stored animal energy. | number; >: `0` | Required; — |
| `max_health` | Initial health and health cap; current reproduction eligibility uses absolute health units. | number; >: `0` | Required; — |
| `living_cost` | Energy charged each step regardless of selected action, before circadian scaling. | number; min: `0` | Required; — |
| `movement_cost` | Additional energy charged for movement actions, before circadian scaling and geography surcharges. | number; min: `0` | Required; — |
| `starvation_damage` | Health lost per step while energy is exhausted. | number; min: `0` | Required; — |
| `vision_radius` | Base radial sight distance in grid cells before optional sunlight and water modifiers. | integer; min: `1`; max: `256` | Required; — |
| `bite_size` | Maximum food units consumed by one successful eat action. | number; min: `0` | Required; — |
| `energy_per_food_unit` | Energy granted per consumed food unit, subject to the animal energy cap. | number; min: `0` | Required; — |
| `water_vision_bonus` | Maximum additional sight cells permitted along open-water rays. | integer; min: `0`; max: `32` | Optional; — |
| `field_of_view_degrees` | Visual angular field centered on heading. Fresh resource eaters default to 150 degrees (+/-75), prey eaters to 210 degrees (+/-105). Explicit 150, 180, 210 or 360 overrides the diet default. At 210, sight extends 15 degrees behind each side; 360 is circular. Captured legacy omission retains 360. Applies to visible targets, mates and witnessed outcomes. Mutual mating visibility also gates reproduction action eligibility and births when required; scent and ordinary movement eligibility remain independent of this visual field. | integer; choices: `[150, 180, 210, 360]` | Optional; `150` |

## `config.species.<name>.body (oneOf variant 2)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial_energy` | Energy granted to a founder or newborn of this species. | number; min: `0` | Required; — |
| `max_energy` | Upper bound on stored animal energy. | number; >: `0` | Required; — |
| `max_health` | Initial health and health cap; current reproduction eligibility uses absolute health units. | number; >: `0` | Required; — |
| `living_cost` | Energy charged each step regardless of selected action, before circadian scaling. | number; min: `0` | Required; — |
| `movement_cost` | Additional energy charged for movement actions, before circadian scaling and geography surcharges. | number; min: `0` | Required; — |
| `starvation_damage` | Health lost per step while energy is exhausted. | number; min: `0` | Required; — |
| `vision_radius` | Base radial sight distance in grid cells before optional sunlight and water modifiers. | integer; min: `1`; max: `256` | Required; — |
| `attack_damage` | Health damage contributed by an attack; simultaneous attackers share kill credit rules. | number; min: `0` | Required; — |
| `attack_cost` | Additional energy cost of selecting attack. | number; min: `0` | Required; — |
| `energy_per_kill` | Energy supplied by a kill, subject to the killer energy cap and shared-kill accounting. | number; min: `0` | Required; — |
| `water_vision_bonus` | Maximum additional sight cells permitted along open-water rays. | integer; min: `0`; max: `32` | Optional; — |
| `field_of_view_degrees` | Visual angular field centered on heading. Fresh resource eaters default to 150 degrees (+/-75), prey eaters to 210 degrees (+/-105). Explicit 150, 180, 210 or 360 overrides the diet default. At 210, sight extends 15 degrees behind each side; 360 is circular. Captured legacy omission retains 360. Applies to visible targets, mates and witnessed outcomes. Mutual mating visibility also gates reproduction action eligibility and births when required; scent and ordinary movement eligibility remain independent of this visual field. | integer; choices: `[150, 180, 210, 360]` | Optional; `210` |

## `config.species.<name>.body (oneOf variant 3)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial_energy` | Energy granted to a founder or newborn of this species. | number; min: `0` | Required; — |
| `max_energy` | Upper bound on stored animal energy. | number; >: `0` | Required; — |
| `max_health` | Initial health and health cap; current reproduction eligibility uses absolute health units. | number; >: `0` | Required; — |
| `living_cost` | Energy charged each step regardless of selected action, before circadian scaling. | number; min: `0` | Required; — |
| `movement_cost` | Additional energy charged for movement actions, before circadian scaling and geography surcharges. | number; min: `0` | Required; — |
| `starvation_damage` | Health lost per step while energy is exhausted. | number; min: `0` | Required; — |
| `vision_radius` | Base radial sight distance in grid cells before optional sunlight and water modifiers. | integer; min: `1`; max: `256` | Required; — |
| `bite_size` | Maximum food units consumed by one successful eat action. | number; min: `0` | Required; — |
| `energy_per_food_unit` | Energy granted per consumed food unit, subject to the animal energy cap. | number; min: `0` | Required; — |
| `water_vision_bonus` | Maximum additional sight cells permitted along open-water rays. | integer; min: `0`; max: `32` | Optional; — |
| `field_of_view_degrees` | Visual angular field centered on heading. Fresh resource eaters default to 150 degrees (+/-75), prey eaters to 210 degrees (+/-105). Explicit 150, 180, 210 or 360 overrides the diet default. At 210, sight extends 15 degrees behind each side; 360 is circular. Captured legacy omission retains 360. Applies to visible targets, mates and witnessed outcomes. Mutual mating visibility also gates reproduction action eligibility and births when required; scent and ordinary movement eligibility remain independent of this visual field. | integer; choices: `[150, 180, 210, 360]` | Optional; `210` |
| `attack_damage` | Health damage contributed by an attack; simultaneous attackers share kill credit rules. | number; min: `0` | Required; — |
| `attack_cost` | Additional energy cost of selecting attack. | number; min: `0` | Required; — |
| `energy_per_kill` | Energy supplied by a kill, subject to the killer energy cap and shared-kill accounting. | number; min: `0` | Required; — |

## `config.species.<name>.champion_selection`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `criterion` | Champion ranking objective; permitted values and role restrictions are validated separately. | value; choices: `["health", "kills", "lifespan", "food", "balanced", "lineage"]` | Required; — |
| `survival_steps_per_kill` | Age normalization for the survival bonus in balanced predator selection. | number; min: `1`; max: `10000000` | Optional; `300` |
| `max_survival_bonus` | Maximum survival bonus added to kills by balanced predator scoring. | number; min: `0`; max: `100` | Optional; `2` |
| `lineage_min_age_steps` | Lineage maturity gate; defaults to reproduction.min_age_steps (at least one step). | integer; min: `1`; max: `10000000` | Optional; — |
| `lineage_qualification` | Lineage qualification policy: original generation-first ranking or feeding/hunting and productive-offspring evidence. Fresh hunters default to self_sufficient; captured legacy absence retains legacy rules. | value; choices: `["legacy", "self_sufficient"]` | Optional; — |
| `lineage_self_sufficiency` | Species-owned thresholds for self-sufficient lineage selection; changes selection only, not physical reproduction or brain inputs. | object | Optional; — |

## `config.species.<name>.champion_selection.lineage_self_sufficiency`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `min_energy_gained` | Minimum actual food/prey energy earned during the observed evidence window; defaults to species initial energy. | number; min: `1e-06`; max: `1000000000000.0` | Optional; — |
| `min_kills` | Minimum personal kills during the evidence window; defaults to two for hunters and zero for resource eaters. | integer; min: `0`; max: `10000000` | Optional; — |
| `min_energy_coverage` | Minimum earned food energy divided by realized energy debits; one requires full coverage. Does not include unpaid demand during starvation. | number; min: `0.01`; max: `100` | Optional; `1.0` |
| `min_offspring` | Minimum direct children independently meeting the same self-sufficiency standard for full parent qualification. | integer; min: `1`; max: `10000000` | Optional; `1` |
| `generation_cap` | Maximum generation tie-breaker after productive offspring count; zero ignores generation depth. | integer; min: `0`; max: `10000000` | Optional; `3` |

## `config.species.<name>.rewards`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `per_energy_gained` | Reward per actual energy unit gained from feeding/hunting. | number; min: `-100000`; max: `100000` | Required; — |
| `per_energy_cost` | Reward coefficient on charged energy demand; normally negative to penalize effort. | number; min: `-100000`; max: `0` | Optional; `0` |
| `failed_action` | Additional reward/penalty when an attempted action fails. | number; min: `-100000`; max: `0` | Optional; `0` |
| `per_offspring` | Reward credited to a successful parent for producing offspring. | number; min: `0`; max: `100000` | Optional; `0` |
| `per_damage_taken` | Reward coefficient per health damage received; normally negative. | number; min: `-100000`; max: `100000` | Required; — |
| `death` | Terminal reward/penalty when the animal dies. | number; min: `-100000`; max: `100000` | Required; — |
| `per_damage_dealt` | Optional reward per actual damage point credited to this attacker; omitted means zero. | number; min: `0`; max: `100000` | Optional; `0` |

## `config.species.<name>.mutation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable the containing optional feature; meaning and required companion fields depend on that feature. | boolean | Required; — |
| `probability_per_birth` | Probability of attempting a mutation on an individual newborn. | number; min: `0`; max: `1` | Required; — |
| `max_changed_weights` | Maximum distinct eligible matrix weights selected in a successful mutation event. | integer; min: `1`; max: `1024` | Required; — |
| `noise_std` | Standard deviation of additive Gaussian mutation noise. | number; min: `0`; max: `1` | Required; — |

## `config.species.<name>.reproduction`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable the containing optional feature; meaning and required companion fields depend on that feature. | boolean | Required; — |
| `mate_radius` | Proximal mate distance in cells, combined with same-species, physical-route and birth-space checks. | integer; min: `1`; max: `10` | Optional; — |
| `intent_steps` | Base consent duration including the explicit reproduce step. New experiments use safe-movement persistence and age-scaled youth windows; captured legacy configs retain their original rules. | integer; min: `1`; max: `128` | Optional; `5` |
| `health_threshold` | Each parent's health must be strictly above this absolute value to reproduce. | number; min: `0` | Required; — |
| `min_age_steps` | Central age in steps at which an animal can first become eligible to reproduce. | integer; min: `1`; max: `10000000` | Required; — |
| `cooldown_steps` | Central number of age steps required between successful reproductions. | integer; min: `1`; max: `10000000` | Required; — |
| `age_deviation_pct` | First-maturity window half-width as a percentage of min_age_steps; takes precedence over legacy absolute deviation. | number; min: `0`; max: `100` | Optional; — |
| `age_deviation_steps` | Legacy first-maturity window half-width in absolute steps; prefer age_deviation_pct. | integer; min: `0`; max: `10000000` | Optional; — |
| `cooldown_deviation_pct` | Cooldown window half-width as a percentage of cooldown_steps; takes precedence over legacy absolute deviation. | number; min: `0`; max: `100` | Optional; — |
| `cooldown_deviation_steps` | Legacy cooldown window half-width in absolute steps; prefer cooldown_deviation_pct. | integer; min: `0`; max: `10000000` | Optional; — |
| `min_energy` | Minimum current energy required from each eligible parent. | number; min: `0` | Required; — |
| `energy_cost` | Energy charged to each successful parent at reproduction; not a full health reset. | number; min: `0.001` | Required; — |
| `max_population` | Living population cap for this exact species; includes founders and children. | integer; min: `0`; max: `10000` | Required; — |
| `intent_persistence` | New experiments retain explicitly chosen consent through rest, safe successful dry walking and turning. Unsafe/blocked movement, swimming, acute harm during movement/turns and other actions cancel it. Legacy captured configs without this field retain rest_only. | string; choices: `["rest_only", "safe_movement"]` | Optional; `"safe_movement"` |
| `youth_drive` | Core early-adult motivation in new experiments: smooth age- and health-scaled successful-birth rewards and consent durations. Does not change policy inputs or force reproduction. Missing legacy captured blocks preserve old rewards/windows. | object | Optional; — |
| `mate_observation` | Mate target choice: nearest visible opposite-sex conspecific, nearest personally eligible mate, or consenting (personally eligible mates with visible active intent first, then nearest). Mutual visibility applies when required; no top-k truncation or automatic consent. | string; choices: `["nearest", "eligible", "consenting"]` | Optional; `"eligible"` |
| `mate_progress_reward` | Maximum ready-mate approach reward per lifetime. Requires both animals ready before and after the actor's permitted dry approach action and the target visible at both ends. Distance mode credits walking; aligned mode can also credit voluntary turning. Shared credit caps retargeting. Zero or legacy omission disables shaping; private ledger is absent from replay animal fields. | number; min: `0`; max: `10` | Optional; `0.5` |
| `require_mutual_visibility` | Require both parents to be in each other’s current visual range, heading field and unobstructed sight for mate cues, reproduction masks and births. Fresh runs default to true; exact legacy restores with this field absent retain line-of-sight-only mating. Independent of nearest-k truncation and never substitutes for mutual consent. | boolean | Optional; `true` |
| `mate_progress_mode` | Bounded private approach feedback: distance preserves existing successful dry-walk credit; aligned also credits voluntary dry turns that improve distance-plus-heading cost toward an eligible visible mate. Aligned mode rejects the whole step if the actor is displaced or drifts, even after walking. Both reuse one nonrenewing lifetime credit budget, require personal readiness and configured mutual sight, and never force actions or consent. Captured omission retains distance. | string; choices: `["distance", "aligned"]` | Optional; `"distance"` |

## `config.species.<name>.reproduction.youth_drive`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `rise_steps` | Steps after the central minimum reproduction age over which drive rises linearly from zero to its peak. | integer; min: `1`; max: `10000000` | Optional; `50` |
| `peak_steps` | Steps spent at the age-envelope peak before the smooth decline. | integer; min: `0`; max: `10000000` | Optional; `200` |
| `fall_steps` | Steps over which the age envelope declines linearly back to zero; current health further scales drive. | integer; min: `1`; max: `10000000` | Optional; `400` |
| `birth_reward_multiplier` | Maximum multiplier of each consenting successful parent's per_offspring reward at full youth drive. A value of 1 retains the base reward; no bonus is paid for failed attempts. | number; min: `1`; max: `10` | Optional; `2` |
| `intent_steps` | Peak youth consent duration, including the explicit reproduce step. Actual duration interpolates from reproduction.intent_steps; it is granted once, and safe movement does not renew it. | integer; min: `1`; max: `128` | Optional; `15` |

## `config.species.<name>.circadian`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `night_vision_radius_multiplier` | Night-time base sight multiplier; blends toward one at midday, then rounds to a valid grid radius. | number; min: `0.05`; max: `4` | Optional; — |
| `night_living_cost_multiplier` | Night-time living-cost multiplier; blends toward one with sunlight. | number; min: `0.05`; max: `4` | Optional; — |
| `night_movement_cost_multiplier` | Night-time movement-cost multiplier; blends toward one with sunlight. | number; min: `0.05`; max: `4` | Optional; — |

## `config.species.<name>.competition`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable learned physical contests. Fresh loaders default to true and add challenge to the action menu; exact legacy restores retain captured behavior. | boolean | Optional; `true` |
| `damage` | Health damage dealt to the losing same-species animal; no hunting kill credit or kill energy. | number; min: `0`; max: `10000` | Optional; `5.0` |
| `energy_cost` | Energy demand for each explicit challenge attempt, including unavailable or losing attempts. | number; min: `0`; max: `10000` | Optional; `1.0` |
| `food` | Permit contests over the same reachable food patch when the opponent chooses eat or challenge; the winner receives the first normal bite. | boolean | Optional; `true` |
| `blocked_path` | Permit challenges against a same-species blocker ahead; a winning challenger advances only if a valid free retreat exists or the blocker dies. | boolean | Optional; `true` |
| `aggression` | Allow a learned challenge against a cardinally adjacent same-species animal without a food or path objective. Aggression deals damage but grants no feeding or movement priority. | boolean | Optional; `true` |
| `mode` | Legacy learned challenge action, or opt-in automatic same-species preference contests over cells/scarce food. Preference mode forbids aggression-only fights and the challenge action; fresh matching brains required when menus change. | string; choices: `["challenge", "preference"]` | Optional; `"challenge"` |
| `preference_threshold` | Preference mode only: both selected-action scores must strictly exceed this threshold for a fight. Otherwise the higher score gets peaceful priority; ties use the world RNG. | number; min: `0`; max: `1` | Optional; `0.5` |
| `score_temperature` | Contest scoring only, not action sampling. Probability policies use their final probabilities (temperature1 unchanged); other policies use softmax of their action values. Scores are within-animal preferences, not calibrated biological need. | number; min: `1e-06`; max: `1000` | Optional; `1` |

## `config.species.<name>.spawn`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `mode` | Random retains the original seeded placement. Adjacent pairs place same-species opposite-sex founders on neighboring dry cells, respecting spawn zones and walkable slopes. Fails if insufficient disjoint adjacent cells exist. | string; choices: `["random", "adjacent_pairs"]` | Required; `"random"` |

## `config.species.<name>.aging`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable age-related health decay independently of feeding, with aging as its own damage/death cause. Must be true when the optional combat age curve is configured. | boolean | Required; `true` |
| `onset_age_steps` | Central age M at which senescence begins. Individual onset is sampled inclusively from max(1, M - round(M*pct/100)) through M + round(M*pct/100). | integer; min: `1`; max: `10000000` | Required; — |
| `onset_deviation_pct` | Percentage variation around the central onset age, rounded half-up to whole steps. Seed and animal ID determine the private reproducible draw without advancing action, placement or learning RNGs. | number; min: `0`; max: `100` | Required; — |
| `health_decay_increment` | Positive increase in health damage per senescent step. At elapsed senescent step n (starting at 1), damage is min(current health, n * this increment). There is no configured maximum age or terminal age cutoff. | number; min: `1e-09`; max: `1000000` | Required; — |
| `combat` | Optional age-scaled hunting and competition damage. Requires aging enabled. Maturity is configured separately from reproduction; omission preserves legacy damage. Uses action-start age and the same private senescence onset. | object | Optional; — |

## `config.species.<name>.aging.combat`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `maturity_age_steps` | Explicit combat maturity age. Juvenile damage rises linearly from birth_damage_multiplier at age zero to full damage at this age; never inferred from reproductive maturity. | integer; min: `1`; max: `10000000` | Required; — |
| `birth_damage_multiplier` | Positive fraction of base hunting/competition damage at birth. Growth reaches one at combat maturity. | number; min: `1e-06`; max: `1` | Optional; `0.25` |
| `senescent_decline_per_step` | Linear reduction in adult damage multiplier per step after the private health-senescence onset; zero disables the late-life decline, not juvenile growth. | number; min: `0`; max: `1` | Optional; `0.001` |
| `minimum_damage_multiplier` | Positive lower bound on the senescent multiplier. Final factor is juvenile growth times senescent multiplier; effort and contest winner strength remain unchanged. | number; min: `1e-06`; max: `1` | Optional; `0.25` |

## `config.species.<name>.habitat`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `mode` | Land requires swim to enter water; aquatic moves normally in water and suffers progressive stranding on dry ground; flying crosses water/elevation without water damage or current drift. | string; choices: `["land", "aquatic", "flying"]` | Optional; `"land"` |
| `vision` | Aquatic sight controls: fresh runs limit dry target cells to radius 2 from either surface and all stranded sight to radius 2 with one globally nearest visible animal. Water-to-water sight remains normal. Cannot combine with legacy water_only_vision. Captured absence preserves earlier sight. | object | Optional; — |
| `water_only_vision` | Legacy aquatic sight switch: true permits only water target cells, including while stranded; false retains ordinary cross-shore sight. Captured omission is preserved. Fresh runs now use habitat.vision instead when neither control is supplied. Cannot combine with vision; other habitat modes ignore this field. | boolean | Optional; — |
| `movement_energy_multiplier` | Multiplies ordinary movement energy cost, default 1.5 for flying and 1 for other modes; does not change action selection. | number; min: `1`; max: `100` | Optional; — |
| `dry_energy_cost` | Additional energy spent per dry step by aquatic animals. | number; min: `0`; max: `10000` | Optional; `2` |
| `dry_damage` | Health damage on the first consecutive dry step of an aquatic animal. | number; min: `0`; max: `10000` | Optional; `1` |
| `dry_damage_growth` | Additional stranding damage per consecutive dry step beyond the first; entering water resets the private counter. | number; min: `0`; max: `10000` | Optional; `0.05` |

## `config.species.<name>.habitat.vision`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `land_radius` | Additional Euclidean cap for dry target cells seen by aquatic animals, whether the observer is in water or stranded. Fresh normalization defaults to 2; captured omission preserves unrestricted land targets. Normal range, heading and wall occlusion still apply; observation scales are unchanged. | integer; min: `1`; max: `128` | Optional; `2` |
| `stranded_radius` | Additional Euclidean radius cap while an aquatic observer is on dry ground. Heading, wall occlusion and normal range still apply; numeric observation scales stay configured-radius based. | integer; min: `1`; max: `128` | Optional; `2` |
| `stranded_animal_limit` | Maximum distinct currently visible animals across all species/roles while stranded, ranked by squared distance then animal ID. Resource slots are separate. Input dimensions and physical action eligibility do not change. | integer; min: `1`; max: `64` | Optional; `1` |

## `config.species.<name>.feeding`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `resources` | Permit resource feeding. Defaults to true for resource and omnivore diets, false for prey diets. | boolean | Optional; — |
| `prey` | Map edible other species names to food values. Omission means no targets in an explicit feeding block; same-species hunting is disallowed. | object | Optional; — |
| `resource_energy_per_unit` | Energy per resource unit; defaults to body.energy_per_food_unit. | number; min: `0`; max: `100000` | Optional; — |
| `resource_reward_multiplier` | Multiplier on resource energy-gained feedback; defaults to one. | number; min: `0`; max: `100000` | Optional; — |
| `threats` | Known species perceived as threats in V8, independently of food. Explicit block omission means no threats; self-species may be named for competition. | array; unique items: `true`; items: string; min length: `1` | Optional; — |

## `config.species.<name>.feeding.prey.<name>`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `energy_per_kill` | Energy from one kill of this species, capped by missing body energy; defaults to body.energy_per_kill. | number; min: `0`; max: `100000` | Optional; — |
| `reward_multiplier` | Multiplier on feeding feedback for this species; defaults to one and never directly biases action logits. | number; min: `0`; max: `100000` | Optional; — |

## `config.brains.<name> (q_network)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"q_network"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `1`; items: integer; min: `1`; max: `256` | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `replay_capacity` | Maximum stored experience transitions for replay-based learners. | integer; min: `1`; max: `1000000` | Required; — |
| `learning_starts_after` | Minimum collected experiences before replay-based optimization begins. | integer; min: `1`; max: `1000000` | Required; — |
| `train_every_steps` | Decision-step interval between replay updates or GRPO trial requests, depending on algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `target_update_every_training_steps` | Optimizer-update interval between target-network synchronizations. | integer; min: `1`; max: `1000000` | Required; — |
| `exploration` | Epsilon-greedy action-exploration schedule for value-based learners. | object | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (q_network).exploration`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial` | Initial epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `minimum` | Minimum epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `decay_per_decision` | Multiplicative epsilon decay per decision, bounded by minimum. | number; min: `0`; max: `1` | Required; — |

## `config.brains.<name> (q_network).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (q_network).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (q_network).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (q_network).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (q_network).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (ppo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"ppo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `auxiliary_consequence` | Optional private supervised outcome head training PPO hidden features on own rollout inputs with consequence estimates zeroed. Requires consequence_observation; actor rollout remains on-policy. | object | Optional; — |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (ppo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (ppo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (ppo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (ppo).auxiliary_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `coefficient` | Weight of confidence-weighted physical outcome prediction loss during accepted PPO minibatch updates. | number; min: `1e-06`; max: `1` | Required; — |

## `config.brains.<name> (ppo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (ppo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (ppo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (a2c)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"a2c"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (a2c).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (a2c).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (a2c).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (a2c).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (a2c).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (a2c).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (reinforce)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"reinforce"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `max_episode_steps` | REINFORCE trajectory flush horizon; align with the episode schedule as appropriate. | integer; min: `1`; max: `10000000` | Required; — |
| `baseline_decay` | Moving-baseline decay factor used by REINFORCE. | number; min: `0`; max: `1` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (reinforce).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (reinforce).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (reinforce).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (reinforce).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (reinforce).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (reinforce).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (grpo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"grpo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `kl_coefficient` | GRPO penalty weight for divergence from its reference policy. | number; min: `0`; max: `10` | Required; — |
| `group_size` | Number of matched GRPO trials compared at an update opportunity. | integer; min: `2`; max: `8` | Required; — |
| `rollout_horizon` | Simulation-step horizon of each GRPO trial. | integer; min: `1`; max: `16` | Required; — |
| `train_every_steps` | Decision-step interval between replay updates or GRPO trial requests, depending on algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `128` | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (grpo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (grpo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (grpo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (grpo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (grpo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (grpo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (recurrent_ppo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"recurrent_ppo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `recurrent_size` | GRU memory width for recurrent PPO; part of model compatibility. | integer; min: `1`; max: `128` | Required; — |
| `sequence_length` | Maximum recurrent training sequence length. | integer; min: `1`; max: `128` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (recurrent_ppo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (recurrent_ppo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (recurrent_ppo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (recurrent_ppo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (recurrent_ppo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (recurrent_ppo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (maskable_ppo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"maskable_ppo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `auxiliary_consequence` | Optional private supervised outcome head training PPO hidden features on own rollout inputs with consequence estimates zeroed. Requires consequence_observation; actor rollout remains on-policy. | object | Optional; — |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (maskable_ppo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (maskable_ppo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (maskable_ppo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (maskable_ppo).auxiliary_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `coefficient` | Weight of confidence-weighted physical outcome prediction loss during accepted PPO minibatch updates. | number; min: `1e-06`; max: `1` | Required; — |

## `config.brains.<name> (maskable_ppo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (maskable_ppo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (maskable_ppo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (mappo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mappo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `critic_hidden_layers` | MAPPO centralized critic widths; the local actor remains a separate route. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (mappo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (mappo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (mappo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (mappo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (mappo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (mappo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (qrdqn)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"qrdqn"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `replay_capacity` | Maximum stored experience transitions for replay-based learners. | integer; min: `1`; max: `1000000` | Required; — |
| `learning_starts_after` | Minimum collected experiences before replay-based optimization begins. | integer; min: `1`; max: `1000000` | Required; — |
| `train_every_steps` | Decision-step interval between replay updates or GRPO trial requests, depending on algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `target_update_every_training_steps` | Optimizer-update interval between target-network synchronizations. | integer; min: `1`; max: `1000000` | Required; — |
| `exploration` | Epsilon-greedy action-exploration schedule for value-based learners. | object | Required; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `num_quantiles` | Number of return quantiles per action in QR-DQN. | integer; min: `2`; max: `128` | Required; — |
| `huber_threshold` | Huber transition threshold for quantile-regression loss. | number; min: `1e-05`; max: `100` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (qrdqn).exploration`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial` | Initial epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `minimum` | Minimum epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `decay_per_decision` | Multiplicative epsilon decay per decision, bounded by minimum. | number; min: `0`; max: `1` | Required; — |

## `config.brains.<name> (qrdqn).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (qrdqn).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (qrdqn).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (qrdqn).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (qrdqn).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (qrdqn).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (lstm_ppo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"lstm_ppo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `clip_ratio` | PPO/GRPO policy-ratio clipping width around one. | number; min: `0.001`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `epochs` | Optimizer passes over a collected PPO/GRPO rollout or trial group. | integer; min: `1`; max: `20` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `target_kl` | Optional KL early-stop threshold during repeated policy optimization. | number; min: `0`; max: `1` | Optional; — |
| `recurrent_size` | GRU memory width for recurrent PPO; part of model compatibility. | integer; min: `1`; max: `128` | Required; — |
| `sequence_length` | Maximum recurrent training sequence length. | integer; min: `1`; max: `128` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (lstm_ppo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (lstm_ppo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (lstm_ppo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (lstm_ppo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (lstm_ppo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (lstm_ppo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (trpo)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"trpo"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `gae_lambda` | Lambda controlling the temporal bias/variance balance of generalized advantage estimates. | number; min: `0`; max: `1` | Required; — |
| `entropy_coefficient` | Weight of the entropy term encouraging action diversity in the policy objective. | number; min: `0`; max: `1` | Required; — |
| `value_coefficient` | Weight of the value-prediction loss for actor-critic methods. | number; min: `0`; max: `10` | Required; — |
| `rollout_steps` | Collected transition count at which an on-policy rollout update is triggered. | integer; min: `1`; max: `4096` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `normalize_advantages` | Whether the supported learner normalizes its collected advantages. | boolean | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `value_epochs` | Number of independent critic fitting epochs per TRPO rollout. | integer; min: `1`; max: `20` | Required; — |
| `max_kl` | Maximum empirical old-to-new categorical policy KL accepted by TRPO backtracking. | number; min: `1e-06`; max: `1` | Required; — |
| `cg_iterations` | Maximum conjugate-gradient iterations for the TRPO natural-gradient direction. | integer; min: `1`; max: `50` | Required; — |
| `cg_damping` | Positive diagonal damping added to the TRPO Fisher-vector product. | number; min: `1e-06`; max: `10` | Required; — |
| `cg_tolerance` | Squared residual tolerance for the TRPO conjugate-gradient solve. | number; min: `1e-16`; max: `1` | Required; — |
| `backtrack_steps` | Maximum tested fractions of the TRPO policy step. | integer; min: `1`; max: `30` | Required; — |
| `backtrack_coefficient` | Multiplicative step shrinkage between TRPO backtracking candidates. | number; min: `0.01`; max: `0.99` | Required; — |
| `accept_ratio` | Minimum actual-to-predicted surrogate improvement ratio for a TRPO candidate. | number; min: `0`; max: `1` | Required; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (trpo).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (trpo).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (trpo).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (trpo).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (trpo).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (trpo).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (discrete_sac)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"discrete_sac"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `4096` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `replay_capacity` | Maximum private replay experiences retained by one Discrete SAC animal. | integer; min: `1`; max: `1000000` | Required; — |
| `learning_starts_after` | Minimum replay size before Discrete SAC updates; must fit replay capacity. | integer; min: `1`; max: `1000000` | Required; — |
| `train_every_steps` | Animal decision interval between eligible Discrete SAC updates. | integer; min: `1`; max: `1000000` | Required; — |
| `temperature` | Fixed positive entropy temperature for Discrete SAC actor and soft value targets. | number; min: `1e-06`; max: `10` | Required; — |
| `target_tau` | Polyak fraction of current critic parameters copied into target critics after each update. | number; min: `1e-06`; max: `1` | Required; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (discrete_sac).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (discrete_sac).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (discrete_sac).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (discrete_sac).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (discrete_sac).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (discrete_sac).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (dqn)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"dqn"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `replay_capacity` | Maximum stored experience transitions for replay-based learners. | integer; min: `1`; max: `1000000` | Required; — |
| `learning_starts_after` | Minimum collected experiences before replay-based optimization begins. | integer; min: `1`; max: `1000000` | Required; — |
| `train_every_steps` | Decision-step interval between replay updates or GRPO trial requests, depending on algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `target_update_every_training_steps` | Optimizer-update interval between target-network synchronizations. | integer; min: `1`; max: `1000000` | Required; — |
| `exploration` | Epsilon-greedy action-exploration schedule for value-based learners. | object | Required; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `huber_threshold` | Positive Huber TD-error threshold for scalar DQN updates. | number; min: `1e-05`; max: `100` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (dqn).exploration`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial` | Initial epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `minimum` | Minimum epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `decay_per_decision` | Multiplicative epsilon decay per decision, bounded by minimum. | number; min: `0`; max: `1` | Required; — |

## `config.brains.<name> (dqn).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (dqn).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (dqn).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (dqn).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (dqn).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (dqn).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (ddqn)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"ddqn"` | Required; — |
| `observation_version` | Observation layout: 1 legacy, 2 terrain, 3 mating, 4 consent, 5 forward/right spatial coordinates and attack/eat/swim opportunity inputs. Older layouts retain their semantics; changing versions requires compatible fresh weights. Version 6 encodes V5 cues as soft categories, retains exact flags and requires compatible fresh weights. Version 7 uses compact numeric cues, summarized personal movement, four-value scent bearings and configured-action consequence rows; earlier versions remain supported. V8 uses configured food/threat relationships and four habitat cues over compact V7. | value; choices: `[1, 2, 3, 4, 5, 6, 7]`; max: `8` | Optional; — |
| `learning_rate` | Base optimizer update rate before the species multiplier. | number; min: `1e-06`; max: `0.1` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `batch_size` | Samples per optimizer batch; exact interpretation depends on replay or rollout algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `replay_capacity` | Maximum stored experience transitions for replay-based learners. | integer; min: `1`; max: `1000000` | Required; — |
| `learning_starts_after` | Minimum collected experiences before replay-based optimization begins. | integer; min: `1`; max: `1000000` | Required; — |
| `train_every_steps` | Decision-step interval between replay updates or GRPO trial requests, depending on algorithm. | integer; min: `1`; max: `1000000` | Required; — |
| `target_update_every_training_steps` | Optimizer-update interval between target-network synchronizations. | integer; min: `1`; max: `1000000` | Required; — |
| `exploration` | Epsilon-greedy action-exploration schedule for value-based learners. | object | Required; — |
| `network` | Neural architecture used by this controller; each animal has its own live parameters. | object | Required; — |
| `huber_threshold` | Positive Huber TD-error threshold for scalar DQN updates. | number; min: `1e-05`; max: `100` | Required; — |
| `max_grad_norm` | Global gradient-norm clipping threshold before optimizer updates. | number; min: `1e-05`; max: `100` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `movement_history_steps` | Previous simulation steps of personal top-k animal sightings to retain. Zero disables the appended movement block; unseen positions are never backfilled and last-seen confidence fades over this window. | integer; min: `0`; max: `16` | Optional; `0` |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `social_observation` | Opt-in pooled recent visible same-species action/outcome summaries (24 additional inputs). No identities or exact rewards. | object | Optional; — |
| `consequence_observation` | Fresh runs append consequence knowledge by default; explicit false opts out. General species_action estimates are the fresh default; context and both remain explicit alternatives. V1-V5 numeric layouts use 48 values per scope, V6 expands soft memberships, and V7 uses four values per configured action. Captured legacy omission stays disabled and existing signatures are never padded. Requires consequence_learning.enabled. | boolean | Optional; `true` |
| `consequence_scope` | Fresh default species_action provides general published same-species action estimates independent of state or mask. Explicit context gives state-matched estimates; both concatenates general then context. Each has confidence, harm, feeding and birth estimates. Captured enabled legacy omission retains context. Requires consequence_observation=true; changes model compatibility. | string; choices: `["context", "species_action", "both"]` | Optional; `"species_action"` |
| `soft_categories` | V6 only: fixed-length, strictly increasing soft-category knots on normalized V5 values. Omitted groups use defaults. Endpoints remain fixed; values beyond the represented range saturate. | object | Optional; — |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `late_consequence` | V7 private learned output adjustment, enabled by default for fresh consuming V7 brains of all algorithms. Published consequence evidence bypasses the physical trunk and stays frozen in each training sample. Set consequence_integration to input and omit this block for the historical input route. | object | Optional; — |
| `consequence_integration` | Fresh V7 consequence routing: late sends saved evidence to a private learned output adjustment, input keeps the historical full-vector network. Raw legacy omission retains input routing. Late requires late_consequence after fresh normalization. | string; choices: `["input", "late"]` | Optional; `"late"` |
| `group_observation` | Opt-in eight-value visible same-species group geometry for learned following through existing movement actions. V7/V8 only; private brains, no forced grouping or proximity reward. Changes model signature. | object | Optional; — |

## `config.brains.<name> (ddqn).exploration`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial` | Initial epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `minimum` | Minimum epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `decay_per_decision` | Multiplicative epsilon decay per decision, bounded by minimum. | number; min: `0`; max: `1` | Required; — |

## `config.brains.<name> (ddqn).network`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `type` | Algorithm identifier for a brain, or architecture identifier inside network; allowed values depend on the object. | value; exact: `"mlp"` | Required; — |
| `hidden_layers` | Hidden processing-layer widths in order; location differs between legacy Q-network and network-based templates. | array; min items: `1`; max items: `4`; items: integer; min: `1`; max: `256` | Required; — |
| `activation` | Hidden-layer activation function; current supported architecture uses tanh. | value; exact: `"tanh"` | Optional; — |

## `config.brains.<name> (ddqn).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (ddqn).social_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `history_steps` | Recent observed steps pooled for collective action/outcome rates; no hidden outcomes are backfilled. | integer; min: `1`; max: `16` | Optional; `4` |
| `max_neighbors` | Maximum nearest visible same-species neighbors sampled per observer per step before aggregation. | integer; min: `1`; max: `16` | Optional; `8` |

## `config.brains.<name> (ddqn).soft_categories`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `distance` | Normalized distance membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.3, 1.0]` |
| `energy` | Normalized energy membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `4`; max items: `4`; items: number | Optional; `[0.0, 0.25, 0.75, 1.0]` |
| `health` | Normalized health membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `level` | Normalized level membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.5, 1.0]` |
| `depth` | Normalized depth membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `elevation` | Normalized elevation membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.1, 1.0]` |
| `climb` | Normalized climb membership centers; fixed endpoints -1.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[-1.0, -0.1, 0.0, 0.1, 1.0]` |
| `speed` | Normalized speed membership centers; fixed endpoints 0.0 and 1.4142135623730951. | array; min items: `3`; max items: `3`; items: number | Optional; `[0.0, 0.25, 1.4142135623730951]` |
| `outcome` | Normalized outcome membership centers; fixed endpoints 0.0 and 1.0. | array; min items: `5`; max items: `5`; items: number | Optional; `[0.0, 0.001, 0.01, 0.1, 1.0]` |

## `config.brains.<name> (ddqn).late_consequence`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `max_adjustment` | Maximum absolute learned consequence residual added to each action logit. | number; min: `0.001`; max: `10` | Optional; `2` |

## `config.brains.<name> (ddqn).group_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `radius` | Maximum peer distance in cells, additionally limited by the observer's current visual rules. | integer; min: `1`; max: `32` | Optional; `6` |
| `max_neighbors` | Nearest visible same-species peers retained for the summary, ordered by squared distance then identity. | integer; min: `1`; max: `32` | Optional; `8` |

## `config.brains.<name> (gep)`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `observation_version` | Source sensory layout projected into compact geography-aware case features; existing observation versions remain unchanged. | value; choices: `[7, 8]` | Required; — |
| `observation_top_k` | Maximum visible target slots per food/prey/predator category; unused slots are zero-filled. | integer; min: `1`; max: `16` | Optional; `1` |
| `observation_actions` | V7 ordered action contract, resolved from the species allowed_actions; incompatible order changes require matching weights. | array; min items: `1`; unique items: `true`; items: value; choices: `["move_forward", "move_backward", "strafe_left", "strafe_right", "turn_left", "turn_right", "rest", "eat", "attack", "swim", "reproduce", "challenge"]` | Optional; — |
| `scent_observation` | Optional automatic scent inputs: nine local sector strengths per separated group or one blended field for all animals. Requires scent_trails.enabled; omission disables this brain's scent inputs. | object | Optional; — |
| `consequence_observation` | Experience matching uses its own personal/species case memories, not neural consequence input blocks. | value; exact: `false` | Optional; — |
| `movement_history_steps` | The first compact experience projection does not consume movement-history blocks. | value; exact: `0` | Optional; — |
| `type` | General Experience Policy (GEP): non-neural compact-state matching with bounded personal and species case memories. | value; exact: `"gep"` | Required; — |
| `discount_factor` | Future-reward discount gamma, applied per simulation transition. | number; min: `0`; max: `1` | Required; — |
| `exploration` | Epsilon-greedy action-exploration schedule for value-based learners. | object | Required; — |
| `gep` | Matching, bounded selective-memory retention, reward horizon and explanation controls; omitted fields use documented defaults. | object | Optional; — |
| `gep_scene` | Optional direct fuzzy scene encoder for GEP/V8. Summarizes all currently visible animals into fixed named-species distance bands and overlapping interaction roles; replaces raw top-k slots. | object | Optional; — |

## `config.brains.<name> (gep).scent_observation`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Sensed species in input-channel order; all names must exist in the environment. | array; min items: `1`; max items: `8`; unique items: `true`; items: string; min length: `1` | Optional; — |
| `radius` | Automatic ground-scent sampling range in orthogonal dry-cell path steps; blocked or wet cells stop propagation. | integer; min: `1`; max: `8` | Optional; `2` |
| `separate_sexes` | Use female then male channels per species; false merges both sexes into one anonymous channel. | boolean | Optional; `true` |
| `mode` | Separated preserves legacy species/sex channels. Blended combines all configured species and sexes into one anonymous nine-sector field; do not specify species or separate_sexes in blended mode. | string; choices: `["separated", "blended"]` | Optional; `"separated"` |

## `config.brains.<name> (gep).exploration`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `initial` | Initial epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `minimum` | Minimum epsilon random-action probability. | number; min: `0`; max: `1` | Required; — |
| `decay_per_decision` | Multiplicative epsilon decay per decision, bounded by minimum. | number; min: `0`; max: `1` | Required; — |

## `config.brains.<name> (gep).gep`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `capacity` | Maximum retained personal state/action prototypes; significant old cases may survive indefinitely. | integer; min: `1`; max: `4096` | Optional; `128` |
| `shared_capacity` | Maximum retained species experience cases; shared knowledge is separate from private policy memory. | integer; min: `1`; max: `16384` | Optional; `512` |
| `neighbors` | Maximum nearest matches selected independently for each candidate action and experience source. | integer; min: `1`; max: `64` | Optional; `5` |
| `metric` | Similarity metric over normalized compact features; cosine is insensitive to overall vector magnitude. | value; choices: `["weighted_euclidean", "cosine", "hybrid"]` | Optional; `"weighted_euclidean"` |
| `bandwidth` | Positive similarity-distance scale used when weighting matched experiences. | number; min: `1e-06`; max: `10` | Optional; `0.35` |
| `merge_distance` | Maximum matching distance for merging compatible state/action cases rather than retaining duplicates. | number; min: `0`; max: `2` | Optional; `0.08` |
| `recency_half_life` | Completed case-update count over which stale evidence influence halves; not simulation steps or a hard memory expiry window. | number; min: `1`; max: `1000000000` | Optional; `2000` |
| `personal_weight` | Relative influence of the owning animal's experience; at least one source weight must be positive. | number; min: `0`; max: `100` | Optional; `1` |
| `species_weight` | Relative influence of same-species experience; no experience crosses species boundaries. | number; min: `0`; max: `100` | Optional; `1` |
| `significance_weight` | Retention weight for outcome significance, including strongly negative failures. | number; min: `0`; max: `100` | Optional; `2` |
| `novelty_weight` | Retention weight for situations poorly represented by other retained cases. | number; min: `0`; max: `100` | Optional; `1` |
| `evidence_weight` | Retention weight for repeatedly supported experience. | number; min: `0`; max: `100` | Optional; `0.25` |
| `recency_weight` | Retention weight for freshness; old significant cases remain eligible for retention. | number; min: `0`; max: `100` | Optional; `0.25` |
| `return_horizon` | Maximum future reward steps credited to an action before updating its case; does not expire retained memories. | integer; min: `1`; max: `128` | Optional; `16` |
| `diagnostics_matches` | Maximum compact matched-case summaries recorded per action; full case banks are never copied into replay samples. | integer; min: `0`; max: `5` | Optional; `3` |
| `group_weights` | Relative importance of compact state groups for matching; at least one resolved weight must be positive. | object | Optional; — |

## `config.brains.<name> (gep).gep.group_weights`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `internal` | Matching weight for the internal feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `food` | Matching weight for the food feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `threat` | Matching weight for the threat feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `mating` | Matching weight for the mating feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `geography` | Matching weight for the geography feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `scent` | Matching weight for the scent feature group. | number; min: `0`; max: `100` | Optional; `1` |
| `neighbors` | Matching weight for fuzzy named-species abundance and neighbor-group features. | number; min: `0`; max: `100` | Optional; `1` |

## `config.brains.<name> (gep).gep_scene`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `species` | Stable ordered list containing every configured species exactly once; order is part of the model contract. | array; min items: `1`; unique items: `true`; items: string | Required; — |
| `distance_bands` | Number of overlapping fuzzy distance bands for each named-species abundance vector; fixes vector width per model. | integer; min: `1`; max: `4` | Optional; `2` |
| `movement_directions` | Number of relative directional movement summaries combining terrain, physical blockers and occupancy. | value; choices: `[4, 8]` | Optional; `4` |
| `abundance_scale` | Positive saturation scale converting weighted visible-neighbor counts to bounded fuzzy abundance. | number; min: `1e-06`; max: `1000` | Optional; `2` |

## `config.experiment`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `runs` | Maximum number of episodes in this experiment; early stopping may finish sooner. | integer; min: `1`; max: `1000000` | Required; — |
| `chain_best_brains` | Initialize later fresh episodes from matching retained champion groups when enabled. | boolean | Optional; `true` |
| `retain_brains_between_runs` | Legacy controller-retention compatibility flag; modern champion chaining is governed by chain_best_brains. | boolean | Required; — |
| `world_seed_policy` | Choose random, fixed or incrementing world seeds across runs; CLI seed overrides are recorded. | value; choices: `["random", "fixed", "increment"]` | Required; — |
| `record_metrics_every_steps` | Simulation-step interval for readable training metric records; final metrics are forced. | integer; min: `1`; max: `1000000` | Required; — |
| `checkpoint_every_runs` | Completed-run interval for intermediate exact checkpoints in the CLI; final state is saved separately. | integer; min: `1`; max: `1000000` | Required; — |
| `grpo_updates_per_step` | Maximum GRPO animal trial updates scheduled in one real-world step. | integer; min: `1`; max: `8` | Optional; — |
| `guard_lineage_chaining` | Retain the previous qualified matching-sex lineage brain when a new episode only provides an unqualified fallback. | boolean | Optional; `true` |
| `promote_only_improved` | Retain best-so-far species/sex/criterion champions; ties keep the incumbent. | boolean | Optional; `true` |
| `early_stopping` | Optional consecutive-run stagnation limit and monitored species. | object | Optional; — |
| `checkpoint_keep_last` | Retain the latest N recovery checkpoints created by this invocation, including final; zero retains all. Existing artifacts are never pruned. | integer; min: `0`; max: `1000000` | Optional; `2` |
| `checkpoint_every_steps` | Periodic full exact-resume checkpoint cadence within each run; zero disables. Run-end checkpoint cadence still applies. | integer; min: `0`; max: `1000000` | Optional; `500` |
| `brain_save_every_steps` | Check best-so-far champions every K steps and persist only strict rank improvements with changed weights; zero disables periodic saves. Run-end archives remain unchanged. | integer; min: `0`; max: `1000000` | Optional; `250` |
| `brain_save_min_score_delta` | Minimum absolute increase in the primary ranking coordinate since the last periodic save; strict lexicographic improvement and changed weights are also required. Uniform abstract score units; does not affect selection or run-end archives. | number; min: `0` | Optional; `0` |
| `checkpoint_shared_metadata` | Binary CLI checkpoints share immutable configuration, action order and signatures in checksummed run-local metadata blobs. Keep the _metadata directory with checkpoint files; false writes self-contained v3 files. | boolean | Optional; `false` |
| `brain_keep_last` | Retain N most recent qualifying improvement-only periodic best-brain milestones, not arbitrary timed snapshots. Zero retains all. Numbered end-of-run champion archives and all playback chunks remain untouched. | integer; min: `0`; max: `1000000` | Optional; `2` |

## `config.experiment.early_stopping`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `patience_runs` | Consecutive completed runs without a selected champion rank improvement; zero disables. | integer; min: `0`; max: `1000000` | Required; — |
| `species` | Configured species to monitor. Omit to watch all; any monitored sex/species improvement resets patience. | array; min items: `1`; unique items: `true`; items: string | Optional; — |

## `config.recording`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable the containing optional feature; meaning and required companion fields depend on that feature. | boolean | Required; — |
| `frame_every_steps` | World-step interval between recorded playback frames; sparse frames omit intermediate events. | integer; min: `1`; max: `1000000` | Required; — |
| `frames_per_chunk` | Maximum committed replay frames per independently loadable chunk. | integer; min: `1`; max: `256` | Required; — |
| `encoding` | Replay representation: legacy full snapshots, JSON deltas or structured binary according to allowed values. | value; choices: `["binary", "delta", "snapshot"]` | Optional; `"binary"` |
| `compression` | Replay transport compression; independent of the logical encoding. | value; choices: `["gzip", "xz", "none"]` | Optional; `"xz"` |
| `compression_level` | Compression effort level used for the selected replay compressor. | integer; min: `1`; max: `9` | Optional; `6` |
| `diagnostics_every_steps` | Step interval for sampled brain inputs/outputs/activations, with chunk-start/final capture rules; zero disables all diagnostic capture. | integer; min: `0`; max: `1000000` | Required; — |
| `record_activations` | Include compact sampled hidden activations for actual-animal playback; does not add weights. | boolean | Optional; `true` |
| `profile` | Training recording preset: full preserves configured cadence, compact uses a diagnostic interval of at least 50 steps (plus chunk-start/final samples) and omits activations, training-only omits replay files. Evaluation/random use full configured recording; enabled=false still disables capture. | value; choices: `["full", "compact", "training-only"]` | Optional; `"full"` |
| `record_last_episodes` | Record only the final K episodes of the configured schedule, capped at its total. -1 records all; 0 disables playback. Original episode numbers and per-episode frame cadence are preserved. Early stopping may end before the selected window; recording profiles/enabled=false can still disable capture. | integer; min: `-1` | Optional; `-1` |

## `config.placement`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enclosure_bounds` | Rectangle [left, top, right, bottom] defining inside, outside and boundary zones. | array; min items: `4`; max items: `4`; items: integer; min: `0`; max: `255` | Required; — |
| `species` | Named species definitions at the root, species spawn-zone assignments under placement, or monitored species names under early_stopping; keys/names must match the environment. | object | Required; — |
| `resources` | Shared food patch placement, capacity and regrowth. | object | Required; — |

## `config.placement.resources`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `boundary_fraction` | Fraction of resource patches allocated near the enclosure boundary. | number; min: `0`; max: `1` | Required; — |
| `inside_fraction` | Fraction of boundary-near resource patches placed on the inside. | number; min: `0`; max: `1` | Required; — |
| `boundary_width` | Width in cells of the boundary-near resource band. | integer; min: `1`; max: `32` | Required; — |

## `config.day_night`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable the containing optional feature; meaning and required companion fields depend on that feature. | boolean | Required; — |
| `cycle_steps` | Number of world steps in a full simulated day, independent of playback speed. | integer; min: `4`; max: `10000000` | Required; — |
| `start_phase` | Initial cycle fraction: zero midnight, 0.25 sunrise, 0.5 midday, 0.75 sunset. | number; min: `0`; max: `1` | Optional; — |

## `config.scent_trails`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Deposit anonymous species/sex ground traces. Omission or false disables scent storage and sensing. | boolean | Required; `false` |
| `lifetime_steps` | Ground-trace lifetime in simulation steps; freshness decreases linearly to zero, and revisiting a cell refreshes its group trace. | integer; min: `2`; max: `256` | Required; — |

## `config.consequence_learning`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `enabled` | Enable training and persistent storage of consequence outcome frequencies; evaluation reads without training. | boolean | Required; `true` |
| `max_contexts` | Maximum context records retained per participating species using deterministic update-order LRU eviction. | integer; min: `16`; max: `8192` | Optional; `512` |
| `horizon_steps` | Observed step window for harm, feeding and birth outcomes; death closes the window and episode truncation discards incomplete windows. | integer; min: `1`; max: `64` | Optional; `16` |
| `update_schedule` | When collected outcome evidence becomes visible as consequence estimates: continuous updates immediately after closed windows; episode freezes the published model and publishes staged evidence before the next episode starts. | string; choices: `["continuous", "episode"]` | Optional; `"continuous"` |
| `persistent_action_totals` | Fresh runs retain general species/action totals independently of bounded context eviction by default. Explicit false preserves context-derived totals; captured legacy omission retains false. Publication follows update_schedule. | boolean | Optional; `true` |

## `config.aquatic_resources`

| Field | Definition | Type and constraints | Required / schema default |
| --- | --- | --- | --- |
| `capacity_per_patch` | Maximum food quantity held by each patch. | number; min: `0.001` | Required; — |
| `initial_quantity_per_patch` | Starting food quantity in each patch; cannot exceed capacity. | number; min: `0` | Required; — |
| `growth_per_step` | Food quantity regenerated per patch per simulation step, capped by capacity. | number; min: `0` | Required; — |
| `appearance` | Water-patch glyph: algae uses aquatic fronds and a surface ripple; plant retains the legacy plant glyph. | string; choices: `["plant", "algae"]` | Optional; `"algae"` |

Field entries documented: **957**.
