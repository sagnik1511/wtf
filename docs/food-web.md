# Selective feeding, habitats and relationship observations

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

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
  "vision": {"land_radius": 2, "stranded_radius": 2, "stranded_animal_limit": 1},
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
| Fresh visual targets | Normal configured sight | Normal configured sight in water; configurable radius/animal cap while stranded | Normal configured sight |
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
and 76 dry patches. Omission means zero water patches; `aquatic_patch_count`
is never added to the total.

An optional top-level block gives water patches their own food budget and glyph:

```json
"aquatic_resources": {
  "capacity_per_patch": 20,
  "initial_quantity_per_patch": 12,
  "growth_per_step": 0.1,
  "appearance": "algae"
}
```

All three numeric fields are required when the block is present. Capacity must
be positive (at least 0.001); initial quantity is between zero and capacity;
growth is nonnegative. Each tick adds growth and clamps quantity to that
patch's capacity. Land patches continue to use `resources`. Surface type comes
from the static terrain: any positive water depth selects aquatic settings.
The settings are independent of which animal visits or eats the patch.

`appearance` accepts `algae` (the default inside this block) or `plant`. Algae
use short water-colored fronds with a surface ripple; empty patches retain only
the ripple. They have no tall land-plant shadow. Choosing `plant` keeps the
leafy glyph while retaining the separate aquatic budget. Omit the entire block
to preserve legacy shared growth/capacity/initial quantity and plant appearance.
Without water patches the block has no effect on food supply.

The maintained coastal watershed supplies this block with the same 20 capacity,
12 initial quantity and 0.1 growth as its land patches; its numeric budget is
unchanged. Food-specific energy gains and rewards remain species feeding rules,
not resource appearance settings. MAPPO's centralized food fraction uses the
combined land/water capacity. Other observation layouts and brain shapes stay
unchanged.

The viewer reads aquatic settings once from recording configuration, classifies
patches through the cached terrain and draws their current recorded quantity.
No patch-kind tag or repeated aquatic configuration is added to dynamic frames.
See the [land/water visual comparison](viewer-visual-reference.md#resource-and-obstacle-motion).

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
old replay codecs remain readable. Rebuild native execution for capability 17
before selecting the C++ engine for the new setup. See [compatibility](compatibility.md).


### Aquatic visual cells

![Illustrative 150-degree sight: waterborne observer sees farther water targets but only close land targets; stranded observer has radius two and one globally nearest animal, with separate resources](assets/diagrams/aquatic-stranded-sight.svg)

The schematic uses normal radius three and an east-facing 150° field. On the
left, water animal #19 and close land animal #7 are visible; farther land animal
#25 exceeds the land cap. On the right, #7 is the nearest animal inside the
stranded footprint, so #19 is not represented. The resource stays separate.
This is an illustrative geometry/selection example, not a recording or a
survival result.

Configure these per-species controls inside `habitat`:

```json
"vision": {
  "land_radius": 2,
  "stranded_radius": 2,
  "stranded_animal_limit": 1
}
```

Aquatic animals see dry target cells only at close range, whether the observer
is in water or on land. Water-to-water sight retains the normal configured
range. A stranded observer additionally has a small footprint for **all**
targets. These are extra Euclidean caps, not replacements for normal sight:

| Observer cell | Target cell | Additional distance limits |
| --- | --- | --- |
| Water | Water | None; normal configured sight |
| Water | Dry | `land_radius` (fresh default 2) |
| Dry | Water | `stranded_radius` (default 2) |
| Dry | Dry | Both `land_radius` and `stranded_radius` |

Every cap uses `dx² + dy² <= radius²`. Normal range, directional water credit,
heading field and wall occlusion still apply; no cap grants extra range.
`land_radius` and `stranded_radius` accept integers 1–128;
`stranded_animal_limit` accepts 1–64.

Only while stranded, the animal can represent the nearest **one distinct
visible animal** by default across all species/roles, ranked by squared distance
then animal ID. A target can occupy several applicable roles. This is a global
identity budget, not one per species or target category. Resource slots do not
consume it; resources still obey the surface/range caps.

Target slots, dedicated mate/peer cues, GEP visible summaries, personal tracking
and social-neighbor inputs apply the identity budget. Physical action masks and
mutual mating geometry remain independent of generic observation selection,
while their visibility checks retain the geometric caps. Numeric feature
normalization uses the original configured sight scale; unused target slots
remain zero. No observation width, saved brain array or dynamic replay field
changes. Dry-ground movement, progressive stranding harm, navigation/habitat
danger and scent retain their rules. These controls do not force escape or
establish a survival improvement.

Fresh loading injects the vision block for aquatic species without either vision
control. If an aquatic species already supplies `vision`, fresh loading fills
missing `land_radius` with 2; omitted stranding controls resolve to 2 and 1.
Exact restore does not inject fresh defaults: captured absence of `vision`
retains ordinary sight; an older captured vision block without `land_radius`
keeps its earlier cross-shore reach while retaining its captured stranding
controls. Explicit legacy `water_only_vision: true` still limits all targets to
water cells; false retains ordinary sight without these new caps. The old and
new controls cannot be combined, and land/flying modes ignore them.

The board and inspector current-sight overlay show the geometric footprint,
including close-range land cells from either surface and the all-target
stranded cap. The sampled observation radar uses its recorded depth to shade
the stranded circle while retaining original numeric axes; it does not
reconstruct the map's per-cell shoreline. Its timestamp can differ from the
current body frame. The animal budget limits inputs, not how many animals
playback displays. See [current sight](viewer-visual-reference.md#terrain-and-current-sight).
