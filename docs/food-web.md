# Selective feeding, habitats and relationship observations

[Worlds and species](worlds/index.md) · [Species recipe](species.md) · [Coastal watershed](geography.md#coastal-watershed-with-four-species) · [Complete tutorial](tutorials/07-food-web-and-habitats.md)

Species can eat selected animal species, resource patches, or both. Feeding and
threat relationships are configured; they are not inferred from species names or
invented by the neural network. The private brain receives the relevant sensed
information and chooses its action. A listed threat does not force fleeing, and
an edible animal does not force an attack.

These are optional source features. The `coastal_watershed` preset combines them
with V8 observations. Existing presets retain V7 and their original terrestrial
feeding rules. This is an ecological modeling extension, not evidence of better
survival, reproduction or biologically calibrated behavior.

## Configuration to learned decisions

![Configured food and threat relations filter sensed targets before private learning and physically validated actions](assets/diagrams/food-web-decisions.svg)

The configuration specifies permissions and numerical feeding value. Visibility
still filters animals before top-k selection. The same animal may be both edible
and threatening; those facts enter separate observation groups. Each animal
keeps its private network, optimizer, recurrent/replay state and random streams.

## Define food and threats separately

Add `feeding` inside a complete species definition. This example is a fragment,
not a complete environment:

```json
"diet": "omnivore",
"feeding": {
  "resources": true,
  "resource_energy_per_unit": 1.5,
  "resource_reward_multiplier": 1.0,
  "prey": {
    "fish": {"energy_per_kill": 30, "reward_multiplier": 1.0},
    "bird": {"energy_per_kill": 35, "reward_multiplier": 1.1}
  },
  "threats": ["larger_hunter"]
}
```

`fish`, `bird` and `larger_hunter` must be actual species keys in that environment.
The [runnable tutorial](tutorials/07-food-web-and-habitats.md) starts from a complete
four-species definition rather than this illustrative fragment.

| Setting | Exact effect |
| --- | --- |
| `diet: "resource"` | Existing resource-eating role; absent `feeding` preserves its original rules |
| `diet: "prey"` | Existing hunting role; absent `feeding` hunts resource-eating species |
| `diet: "omnivore"` | Both feeding mechanisms; requires an explicit `feeding` object and both sets of body feeding fields |
| `feeding.resources` | Permission to consume patches; omitted inside `feeding` defaults true for resource/omnivore diets and false for prey diet |
| `feeding.prey` | Directed edible-species map; omission inside `feeding` means no animal targets |
| `feeding.threats` | Independent list of known species regarded as threats; omission inside `feeding` means none |
| `resource_energy_per_unit` | Overrides body `energy_per_food_unit`; omitted value uses the body setting |
| `prey.<name>.energy_per_kill` | Overrides body `energy_per_kill` for that target; omitted value uses the body setting |
| `resource_reward_multiplier` / per-target `reward_multiplier` | Scale the energy-gain feedback from that source; default 1 |

The edge `A → B` in `A.feeding.prey` permits A to hunt B. It does not permit the
reverse attack. Threat lists are independently directed: an animal can consider
another dangerous even when that other species cannot eat it. Configured food
values never alter action logits directly. A species cannot list itself as food;
same-species fighting remains the separate `challenge` action.

An omnivore needs `eat` and `attack` in its ordered action menu, and body fields
`bite_size`, `energy_per_food_unit`, `attack_damage`, `attack_cost` and
`energy_per_kill`, alongside the ordinary body fields. Keep exact menu order in
the referenced V8 template's `observation_actions`. Compatible templates can be
reused as configuration; live animal weights remain independent.

### Food value and reward accounting

Resource energy is consumed quantity × the configured conversion, capped by the
animal's remaining energy capacity. Kill energy is the configured target value,
also capacity-limited. Existing simultaneous damage attribution and the seeded
choice of one credited killer remain in force; several attackers cannot each
receive a full meal from one kill.

The feeding reward is:

```text
actual energy gained × rewards.per_energy_gained × source reward multiplier
```

The multiplier does not multiply health, attack damage, offspring rewards or
unrelated penalties. A preference therefore changes nutritional value and/or
learning feedback, while hunger, risk and travel effort can still affect the
learned choice. No fixed “best food” policy is installed. See [reward accounting](rewards.md).

## Land, aquatic and flying movement

`habitat` belongs to each species and is separate from food permissions:

```json
"habitat": {
  "mode": "aquatic",
  "movement_energy_multiplier": 1.0,
  "dry_energy_cost": 2.0,
  "dry_damage": 1.0,
  "dry_damage_growth": 0.05
}
```

![One shared grid with habitat-specific movement, survival and birth eligibility](assets/diagrams/habitat-lifecycle.svg)

| Rule | Land | Aquatic | Flying |
| --- | --- | --- | --- |
| Founder cells | Dry | Water | Any unblocked cell |
| Ordinary movement | Dry walking; existing swim entry/exit rules | Through water or onto land without a swim action | Across dry land and water without a swim action |
| River current | Existing fractional drift | Existing fractional drift | No drift |
| Water upkeep/drowning | Existing locomotion/health rules | No terrestrial drowning or water-upkeep penalty | No water upkeep or drowning |
| Uphill effort/climb gate | Existing elevation costs and maximum climb | No terrestrial uphill charge/gate | No terrestrial uphill charge/gate |
| Ordinary movement multiplier | Default 1 | Default 1 | Default 1.5 |
| Resource access | Dry patches | Water patches | Either |
| Mating route and child cells | Suitable dry route/cells | Suitable water route/cells | Either, still respecting walls and bounded route checks |

All animals share one occupancy grid: one animal per cell, including flyers.
The resource-access row applies when `habitat` is explicitly configured. When
`habitat` is absent, legacy resource access remains unrestricted by patch water
depth; use `"habitat": {"mode": "land"}` to require dry resource patches.
An explicitly empty `"habitat": {}` also resolves to land, including this dry-patch
resource restriction; it differs from omitting the object for legacy food access.
Walls and world boundaries block every movement type. Flight has no altitude,
takeoff, landing or airborne invulnerability state. Allowed feeding edges and
the existing adjacent/front attack geometry determine who can attack whom.
Aquatic movement onto land is possible but harmful; the environment does not
automatically steer the animal back to water.

Movement demand uses the animal's body movement cost × its habitat multiplier,
including attempted movement under the existing cost rules. Living and attack
costs remain separate. Day–night modifiers still apply to their existing body
fields. Avoid adding `swim` to aquatic/flying menus: ordinary movement already
handles water and the swim action is ineligible for these modes.

### Progressive stranding

An aquatic animal on dry ground pays `dry_energy_cost` each step and takes:

```text
dry_damage + dry_damage_growth × (consecutive dry steps − 1)
```

With the example values, damage begins 1.00, 1.05, 1.10, … . Returning to water
clears its dry-step count. Actual harm and demand enter the ordinary individual
reward/event accounting; death is recorded with cause `stranding`. A private
`habitat_state` counter is checkpointed for exact continuation. It is not repeated
in animal replay records and does not add a dry-duration input to V8.

### Water resources and placement limits

`resources.aquatic_patch_count` selects the water portion of the existing total:
with `patch_count: 120` and `aquatic_patch_count: 44`, there are 44 water patches
and 76 dry patches. These use the same resource quantity/capacity/growth system;
water patches are not a second vegetation simulation. Omission means zero.

Mixed habitats or aquatic patches currently require explicit obstacles and do
not combine with the enclosure `placement` block. Capacity checks separately
reserve enough dry and wet founder cells and enough suitable resource cells.
Flying founders cannot consume cells needed to place remaining land/aquatic
founders. Adjacent-pair spawning works within each species' suitable habitat,
with even populations and deterministic isolated placement RNGs.

Reproduction still requires same species, opposite sex, maturity, reserves,
cooldown, consent, configured radius, mutual visibility when enabled, and child
space. Habitat suitability replaces the old universal dry-ground restriction;
aquatic species can reproduce in water. Existing life-cycle and inheritance
rules remain independent of the feeding graph.

## Observation version 8

V8 is an explicit opt-in compact layout. It retains V7's numeric encoding, ordered
actions, optional history/scent/social features and separate late consequence
route, with two changes:

1. The three top-k groups become **accessible edible resources**, **configured
   edible animals** and **configured threats**, relative to the observing species.
   Edible/threat groups may overlap. Presence stays explicit; missing slots are
   zero. The same FOV/range/wall filters and stable distance ordering still apply.
2. Four habitat values follow optional scent and precede all social/evidence
   fields: current-cell water depth / 10, front-cell water depth / 10, aquatic-mode
   flag, flying-mode flag. Land is represented by both mode flags being zero.

The dedicated same-species mate block is retained; mates do not need to be edible
or threatening, and general top-k membership does not control mating eligibility.
Resource groups also respect permission and habitat access. Threats are factual
configured cues, not another action mask or a hardwired fear response.

| Ordered block | Width |
| --- | ---: |
| Own state | 8 |
| Resource / edible-animal / threat slots | `9k` |
| Existing terrain | 12 |
| Mating and consent | 12 |
| Configured attack/eat/swim opportunities | `O` |
| Optional movement summaries | `14k` |
| Optional scent | `4C` |
| Habitat | 4 |
| Optional local witnesses | 24 |
| General/context evidence | `4A` per enabled source |

All fourteen learners use the shared V8 observation contract. Their existing
update rules remain unchanged; the separate auxiliary outcome head is still
PPO/masked-PPO only. Late consequence arrays remain private and evidence remains
outside the physical trunk. For exact widths and offsets, enumerate
`compact_layout(template).names` and use `observation_inputs(template)` as in the
[tutorial](tutorials/07-food-web-and-habitats.md). Do not infer semantics solely
from vector length.

## Playback and saved-model compatibility

The viewer uses a diamond for aquatic bodies, a winged chevron for flyers and a
hexagon for land omnivores. These habitat shapes take precedence over diet;
colors still identify species/sex. See the updated [board-piece legend](viewer-visual-reference.md#animals-resources-and-event-markers).
The inspector and saved-brain playground label V8 slots as edible animals and
threats, alongside the habitat input group. Playback remains read-only.
Its basic attributes resolve omitted `feeding.resources` using the diet default
listed above and show an explicitly empty habitat object as land, matching the
simulator's rules rather than treating omitted values as false or unknown.

V1–V7 observations and captured configurations retain their original semantics;
existing presets are not silently promoted. V8 weights require matching V8
signatures. Changing feeding/habitat settings changes the task even when tensor
sizes do not change. Shared consequence imports also compare these physical
contracts, rather than merging knowledge across different food/habitat rules.
New species-static settings remain in existing configuration/recording metadata;
old replay codecs remain readable. Rebuild native execution for capability 12
before selecting the C++ engine for the new setup. See [compatibility](compatibility.md).
