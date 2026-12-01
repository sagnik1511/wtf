# Geography, rivers and elevation

[Configuration](configuration.md) · [Species](species.md) · [Playback](recording.md)

For diagrams and the interactive explorer, see [Physics illustrated](physics.md).

Terrain is optional. Existing environments remain flat unless they select a map.
Optional presets cover several map layouts. Most keep one prey species and one predator species; the coastal watershed uses four species across three movement habitats:

| Environment | Map |
| --- | --- |
| [river_crossing.json](../environments/river_crossing.json) | A river bisects the world, with a fast deep channel and a slower shallow ford |
| [river_crossing_ppo.json](../environments/river_crossing_ppo.json) | The same river map with PPO for both species |
| [river_crossing_strong_predator.json](../environments/river_crossing_strong_predator.json) | PPO prey `[16]`, predator `[128, 64]`, top-k=4 and extended predator sight |
| [river_crossing_strong_predator_deep.json](../environments/river_crossing_strong_predator_deep.json) | The same enhanced river setup with prey `[64, 16]` and predators `[128, 96, 64, 32]` |
| [highlands.json](../environments/highlands.json) | Terraced highlands, a steep central plateau, a climbable north ramp and obstacle approaches |
| [enclosed_valleys.json](../environments/enclosed_valleys.json) | One elevated enclosure, two three-cell-wide gates, an exterior river and boundary-biased food |
| [meandering_river.json](../environments/meandering_river.json) | A2C prey / GRPO predators on a floodplain with river bends, two shallow fords, slow margins and low knolls |
| [river_delta.json](../environments/river_delta.json) | PPO branching delta, three distributaries and dry land between channels |
| [alpine_pass.json](../environments/alpine_pass.json) | PPO rocky ridge, stepped slopes and two broad low passes; no swim action |
| [land_bridge.json](../environments/land_bridge.json) | PPO for both species; two terraced hilltops connected by a three-cell-wide low dry bridge, with shallow shores and still water |
| [land_bridge_behaviors.json](../environments/land_bridge_behaviors.json) | Same hilltops and bridge with ordinary PPO, local social inputs, both consequence scopes, scent/history, day–night and challenges |
| [land_bridge_collective.json](../environments/land_bridge_collective.json) | Same behavior-rich bridge with durable species/action totals and private PPO auxiliary outcome heads |
| [lake_islands.json](../environments/lake_islands.json) | PPO still-water lake, shallow shores, deeper basin and three dry islands |
| [grasslands.json](../environments/grasslands.json) | PPO for both species; open dry plain, sparse rocky outcrops and a low knoll |
| [seaside.json](../environments/seaside.json) | PPO for both species; predator 210°/prey 150° sight, coastline, shallow shore, deeper water and an alongshore current |
| [seaside_150_v6.json](../environments/seaside_150_v6.json) | Same ordinary-PPO collective coast as V5, using opt-in soft semantic observations |
| [seaside_150_v5.json](../environments/seaside_150_v5.json) | Same collective PPO coast as seaside_150, with V5 body-relative inputs and immediate opportunities |
| [seaside_150.json](../environments/seaside_150.json) | PPO coast with 150° vision, visible social outcomes, persistent collective consequences and private auxiliary heads; evidence published between episodes |
| [seaside_social.json](../environments/seaside_social.json) | The same coast with optional [collective learning](social-learning.md) and compact capture |
| [rolling_hills.json](../environments/rolling_hills.json) | PPO for both species; rounded terraced hills, gradual slopes and summit rocks |
| [wetlands.json](../environments/wetlands.json) | PPO for both species; slow shallow channels and two broad dry causeways |
| [canyon.json](../environments/canyon.json) | PPO for both species; stepped walls, broad gaps and a shallow flowing creek |
| [oasis.json](../environments/oasis.json) | PPO for both species; still-water pool, shallow margins and low surrounding dunes |
| [coastal_watershed.json](../environments/coastal_watershed.json) | Four independent A2C species on a 64 × 40 watershed: land grazers and omnivores, aquatic fish and flying omnivores; selective feeding, explicit threats and V8 observations |

```sh
.venv/bin/python -m wtf.cli environments/river_crossing.json --runs 10 --progress
# Alternatives: environments/highlands.json or environments/enclosed_valleys.json
./run.sh
```

`enclosed_valleys.json` uses **DQN for prey and PPO for predators**. The
`river_crossing_ppo.json` preset uses PPO for both; `river_crossing.json` and
`highlands.json` use Q networks. Maintained terrain presets now use V7 compact
observations, history off and blended scent. Earlier terrain
observation versions remain supported. Keep complete observation/action contracts
when switching templates; see [observation versions](observations.md).
Enclosed-valley prey can load matching terrain Q/DQN weights; predators need
matching terrain PPO weights. The river presets provide corresponding compatible
signatures. Dry highlands omits `swim` and has a different action signature.
Older 20-input flat or V2 terrain brains cannot initialize the promoted V7
models. See [sensory migration](configuration.md#v7-sensory-preset-defaults).

## River crossing with stronger predator capacity

Two enhanced river presets share the same map, top-k inputs and predator sight:

| Preset | Prey hidden layers | Predator hidden layers |
| --- | --- | --- |
| `river_crossing_strong_predator.json` | `[16]` | `[128, 64]` |
| `river_crossing_strong_predator_deep.json` | `[64, 16]` | `[128, 96, 64, 32]` |

The separate `_deep` JSON keeps the configured two-/four-hidden-layer networks
available without replacing the earlier architecture. Both use version-7
observations with `observation_top_k: 4`, history off and blended
scent/general consequences (106 inputs each). Predator sight is 14
plus up to 6 across water; prey sight remains 6 plus up to 3. PPO training settings
match `river_crossing_ppo.json`, including the predator learning-rate multiplier
of 1.25. See the [observation layout](observations.md).

```sh
.venv/bin/python -m wtf.cli environments/river_crossing_strong_predator_deep.json --runs 1 --seed 100 --progress
# Earlier network sizes: environments/river_crossing_strong_predator.json
```

This starts with fresh weights. With multiple runs, matching species/sex champion
chaining applies by default; add `--no-chain-brains` for independent starts.
Predator sight can reach 20 cells only when the sight line crosses at least six
water cells. Walls still occlude, and the normal swimming/health/current rules
apply. Both presets preserve the PPO baseline's populations, health, costs,
rewards, reproduction and recording settings.

The current deep networks have 9,560 parameters per prey and 37,704 per predator,
including biases and action/value outputs. They require more computation and
memory; better decisions still need evaluation. To compare architectures, run
both JSONs on matching seeds and align champion criteria.

Weights must match the selected architecture, observation version and k.
The earlier `[16]` prey and `[128, 64]` predator weights cannot initialize the
deeper networks, even with the same observation width. Exact checkpoint resume continues
to use its saved configuration.

## Landscape-inspired maps

### Coastal watershed with four species

![Static coastal watershed map showing two hill regions, a continuous river and lake, shallow crossings, coast and islands](assets/geography/coastal_watershed.svg)

[Map JSON](../maps/coastal_watershed.json) · [Environment JSON](../environments/coastal_watershed.json)

The 64 × 40 map combines western and eastern hills, a meandering river, a lake,
a coastal outlet and offshore islands. Shallow river reaches provide crossings
for land animals while preserving connected water for fish. Elevation rises in
one-unit terraces; rocks block every movement type. The map is an authored test
landscape, not a biological calibration or a hydrological model.

| Species | Initial population | Movement | Configured food | Configured threats |
| --- | --- | --- | --- | --- |
| `grazer` | 20 | Land | Resource patches | `forager` |
| `forager` | 8 | Land | Resources, grazers, fish and birds | None |
| `fish` | 16 | Aquatic | Resource patches | `forager`, `bird` |
| `bird` | 8 | Flying | Resources and fish | `forager` |

These are configurable ecological roles. For example, the forager can hunt an
omnivorous bird, rather than being restricted to resource-eating species.
Threat lists inform observations; they do not force fleeing or prevent an
animal from choosing another action. Food-specific energy gains and reward
multipliers express feeding value without directly biasing action logits.

The preset places 160 of its 480 resource patches in water, leaving 320 dry
patches. Its 1,500-step horizon and low routine energy costs follow the
[coastal energy profile](calibration.md#coastal-watershed-energy-profile).
Aquatic resources use
the existing resource growth system; no separate algae or vegetation life cycle
is implied. Aquatic founders start in water. Flying animals share cells and
attack reach with the other animals, cross water safely and pay a 1.5× movement
energy multiplier. Walls still block them. Aquatic animals stranded on land lose
energy and take progressively increasing damage.

Every species uses a private 16-unit A2C brain with V8 relationship observations,
top-k = 3, blended scent and general late consequences. Day–night lighting is
enabled; personal movement history is off. Matching opposite-sex founders begin
adjacent, but maturity, health, energy, mutual visibility, consent and proximal
mating radii still gate reproduction. Brain types, food relationships, threats,
habitat costs and populations are all JSON controls. This starting configuration
is for exploring the new interactions; it does not establish population stability
or improved learning.

```sh
.venv/bin/python -m wtf run coastal_watershed --engine cpp --runs 1 --seed 100 --progress
```

V8 requires fresh or matching V8 weights. Existing presets and earlier saved
brains keep their captured observation and movement contracts.

### Existing two-species landscapes

The meandering-river preset uses **A2C prey and GRPO predators**. The other three
new presets use **PPO for both species**. Population, health, food and
reproduction settings match `river_crossing_ppo.json`. Meandering-river learning
templates come from `a2c.json` and `grpo.json`. It now uses
[version 7](observations.md#observation-version-7) (61 inputs), a 16-step predator trial horizon
and a 32-step training interval, keeping one GRPO group update per world step.
Each map is 40 × 28 cells. These are stylized landscapes using the existing
swimming, current, elevation and obstacle rules, rather than geographic surveys
or new climate/hydrology models. Terrain is static: there are no tides, seasonal
flooding, erosion, snow, temperature or vegetation-specific effects.

```sh
.venv/bin/python -m wtf.cli environments/meandering_river.json --runs 1 --seed 100 --progress
# Other presets: river_delta.json, alpine_pass.json, lake_islands.json
./run.sh
```

No saved weights are requested by these presets. Multiple runs use the existing
matching species/sex champion chaining unless disabled with `--no-chain-brains`.
The three wet presets keep the river action lists. Meandering river, river delta
and lake islands use 61-input V7 vectors including history and blended scent.
Loading saved weights also requires a matching algorithm and model signature:
meandering-river prey need matching V7 A2C weights and predators need matching
V7 GRPO weights. Previous V2/V3 models cannot initialize the updated preset.
A different landscape can need new learning. Alpine omits `swim` and
water sight bonuses and has a different action signature.

### Meandering floodplain

![Static diagram of a winding river with two shallow fords and low knolls](assets/geography/meandering_river.svg)

[Map JSON](../maps/meandering_river.json). The continuous channel bends across
the floodplain. Two two-row shallow reaches cross its full width, offering lower
health requirements and slower drift than the main channel. Margins are also
shallower and slower than the center. Current vectors follow the configured
downstream direction at each bend; banks stop drift under the existing rules.
Even a shallow ford requires choosing `swim`.

### Branching river delta

![Static diagram of three river distributaries and intervening dry land](assets/geography/river_delta.svg)

[Map JSON](../maps/river_delta.json). One upstream channel fans into three
distributaries, with outward downstream flow in the side branches. Dry regions
between them offer separate feeding areas, reachable by crossing shallow
margins and deeper channel centers. Vectors are authored gameplay currents;
water volume and tidal behavior are not simulated.

### Alpine ridge and passes

![Static diagram of a stepped rocky ridge with two low mountain passes](assets/geography/alpine_pass.svg)

[Map JSON](../maps/alpine_pass.json). Elevation rises from zero to four, with
impassable rock along parts of the crest. Two broad low saddles provide routes
across the ridge. Every unblocked cell belongs to one walking-connected region
with the configured one-unit climb limit. Uphill routes cost additional energy;
the passes offer flatter alternatives. There is no water or swimming action.

### Lake and islands

![Static diagram of a lake with shallow shores, deeper water and three dry islands](assets/geography/lake_islands.svg)

[Map JSON](../maps/lake_islands.json). A shallow shoreline surrounds a deeper
basin and three slightly elevated islands. All lake currents are zero: swimming
is required for travel, with no passive drift helping a crossing. Founders and
food spawn on dry cells, including islands; their placement is randomized, so
each island is not guaranteed food, mates or both species in every run.

These are **static map diagrams**, not screenshots, viewer recordings or evidence
of learned behavior. [Preview provenance and regeneration](assets/geography/README.md)
describe how they are generated directly from the map JSON. The existing
vector animations below illustrate viewer appearance with controlled states. The new layouts have
been checked for loading, navigation structure and recording compatibility;
long-term population balance and reproduction have not been calibrated.

## Plains, coasts and interior landscapes

These six 40 × 28 presets start from the current `ppo.json` ecology: 64 prey,
6 predators, ordinary PPO for both, 1,500 steps and version-7 observations with
history off and blended scent/general consequences.
They keep prey top-k=3, predator top-k=10, proximal mating radii 2/3 and the
baseline's reproduction, health, reward and recording settings. They add
explicit map-defined obstacles and the established swim/climb locomotion costs.
Existing saved runs keep their original captured configuration.

Dry grasslands and rolling hills omit `swim`. Seaside, wetlands, canyon and oasis
include it for both species, with a three-cell water sight bonus. Initial animals
and resources use normal seeded dry-cell placement. Food is not automatically
concentrated at coasts or the oasis; its growth rules remain the same everywhere.
No day–night cycle is forced on these environments; it can be enabled separately.

```sh
.venv/bin/python -m wtf run seaside --runs 1 --seed 100 --progress
# Alternatives: grasslands, rolling_hills, wetlands, canyon, oasis
# Editable source: environments/seaside.json and maps/seaside.json
```

The wet presets have a different action signature from dry PPO brains. Load only
compatible checkpoints/weights; matching shapes alone do not establish effective
behavior on different geography. These layouts have loading, navigation and short
recording smoke checks, rather than a new population-balance calibration.

### Grasslands

![Static map of grasslands](assets/geography/grasslands.svg)

[Environment JSON](../environments/grasslands.json) · [Map JSON](../maps/grasslands.json). A mostly open plain with one low knoll and a few rock clusters. Long unobstructed approaches contrast with the denser existing maps. Grass is represented by the existing food patches, without an added grass-cover or concealment mechanism.

### Seaside

![Static map of seaside](assets/geography/seaside.svg)

[Environment JSON](../environments/seaside.json) · [Map JSON](../maps/seaside.json). One continuous mainland borders a wavy coastline, a shallow shoreline and a deeper offshore band. The authored current runs along the shore. Swimming requires the existing health/energy gates; this does not simulate tides, waves, salinity or an open-ocean boundary.

### Rolling Hills

![Static map of rolling hills](assets/geography/rolling_hills.svg)

[Environment JSON](../environments/rolling_hills.json) · [Map JSON](../maps/rolling_hills.json). Three rounded hills rise in one-unit terraces to elevation three, separated by saddles and low ground. Sparse summit rocks obstruct sight and movement. Slopes use ordinary climb limits and uphill energy costs; hill height alone does not add new line-of-sight occlusion.

Rolling hills uses `uphill_energy_cost: 3.0` for prey and `4.0` for predators,
per elevation unit gained. With the existing `per_energy_cost: -0.01`, an ascent
adds reward −0.03 / −0.04, in addition to ordinary movement/living feedback.
A continuous climb from height 0 to 3 costs 9 / 12 extra energy. Flat/downhill
movement has no climbing surcharge. This adjustment changes effort and feedback;
climbing still takes one replay step per cell and causes no direct health damage.
These stronger costs are an effort setting, not an established population-balance
optimum. Existing recordings and exact checkpoint resumes retain their saved costs.

### Wetlands

![Static map of wetlands](assets/geography/wetlands.svg)

[Environment JSON](../environments/wetlands.json) · [Map JSON](../maps/wetlands.json). Two wandering shallow channels divide dry feeding ground and a small knoll. Two two-row-wide dry causeways connect the banks without swimming. Slow currents apply in water; there is no mud drag, reed cover or seasonal flooding.

### Canyon

![Static map of canyon](assets/geography/canyon.svg)

[Environment JSON](../environments/canyon.json) · [Map JSON](../maps/canyon.json). An incised creek runs between stepped slopes and broken rock walls. Broad wall gaps provide access routes, and two lower-depth creek reaches reduce crossing difficulty. Every unblocked cell is connected with the configured one-unit climb and swimming rules; even the shallow crossings require swim.

### Oasis

![Static map of oasis](assets/geography/oasis.svg)

[Environment JSON](../environments/oasis.json) · [Map JSON](../maps/oasis.json). A small still-water pool has shallow margins, low dune-like rises and scattered rocky outcrops. Animals swim without passive current assistance. This is an oasis-shaped layout, without desert heat, thirst, sand-specific movement costs or special food placement.

## Land bridge

![Actual land-bridge map: two terraced hilltops connected by a low dry crossing](assets/geography/land_bridge.svg)

[Environment JSON](../environments/land_bridge.json) · [Map JSON](../maps/land_bridge.json).
Two rounded landmasses rise through one-unit terraces to **elevation 5**,
sharing a three-cell-wide dry connection at **elevation 0** on a 40 × 28 closed map.
The shore and bridge approaches remain gradual, so existing `max_climb: 1`
permits stepwise ascent. Climbing spends the configured uphill energy cost
(1.0 per height unit for prey; 1.3 for predators), with existing effort feedback.
Height itself does not add sight occlusion or direct health damage. The bridge is ordinary ground: walking needs no swim action or
extra bridge cost. It creates a narrow shared route; existing occupancy rules
apply, without a queue or a new competition mechanism. Shallow shores surround
the land, with deeper still water farther out. Animals may alternatively swim
when their health and action eligibility permit. There is no current,
bridge collapse or species-specific access restriction.

Both species start on available dry cells across the map; they are not assigned
to opposite islands. Food also starts on dry cells. The preset uses ordinary PPO
for both species and retains every episode's configured playback.

```sh
.venv/bin/python -m wtf run land_bridge --runs 1 --steps 1500 --seed 100 --progress
```

Edit the map's `rows` to widen or narrow the connection. The preview above comes
from the actual map, rather than the illustrative animation maps.

### Land bridge with optional behaviors

Use [land_bridge_behaviors.json](../environments/land_bridge_behaviors.json) for
the same hilltops, bridge, populations and ordinary PPO learner settings, with
these existing optional features enabled for both species:

| Feature | Configuration |
| --- | --- |
| Local same-species witnessing | `social_observation`: 4-step history, at most 8 neighbors |
| General and context consequences | `consequence_scope: "both"`; bounded 512-context species tables, 16-step outcome horizon |
| Consequence publication | `update_schedule: "episode"`; publish to brains before the next episode, while individual learning and local sensing continue each step |
| Personal visual movement history | 3 steps; normal visibility and last-seen rules apply |
| Blended anonymous scent | Radius 2, trail lifetime 20 steps; no individual identity or separated scent channels |
| Day–night | 400-step cycle; prey night vision ×0.5, predator ×0.85; living/movement multipliers from the day–night preset |
| Same-species challenges | Learned `challenge` action; food/path/aggression contexts, damage 5 and effort 1 |
| Reproduction | Existing mutual consent, 5-step intent, proximal radii (prey 2, predator 3), and rare child-only mutation |
| Storage and inspection | All episode playbacks, sampled activations, existing improvement-only champions and rolling recovery checkpoints |

```sh
.venv/bin/python -m wtf run land_bridge_behaviors \
  --runs 5 --steps 1500 --seed 100 --progress
```

Start fresh: the added observation blocks and challenge action require a
different model signature from the simple land-bridge preset. Individual brains
remain independent; consequence tables are shared only within each exact species.
The first episode begins with unknown consequence estimates; later episodes can
consume the accumulated published evidence. These combined options demonstrate
integration, not a claim of improved survival or reproduction. Same-species
competition can introduce additional harm and energy use. Change either species'
`competition.enabled` to `false` to disable those contests.

See [collective learning](social-learning.md), [tracking and scent](tracking.md),
[day–night](day-night.md) and [competition](competition.md) for each feature's
semantics. Continuous publication is still selectable with
`--consequence-update-schedule continuous`.

The [collective-learning variant](social-learning.md#auxiliary-outcome-prediction-for-private-ppo-brains)
adds persistent general totals, independent auxiliary outcome heads and front
180° vision without changing this map or movement/reproduction costs. Use `land_bridge_collective` to opt in;
keep `land_bridge_behaviors` for the earlier observation-only setup.

## Recorded terrain previews

These four-second animated SVGs use the current terrain, animal and visibility
renderers with small authored example maps and paths. They are clearly labeled
vector demonstrations, not whole-viewer screenshots, saved experiments or
examples of learned navigation. They follow the site theme and freeze under
reduced motion. [Sources and regeneration](assets/terrains/README.md).
The separate [physics diagrams](physics.md) explain the rules.

### River crossing

![Animated vector demonstration: river crossing; illustrative states, not an experiment recording](assets/viewer/animation-river-crossing.svg)

### Highlands

![Animated vector demonstration: highlands; illustrative states, not an experiment recording](assets/viewer/animation-highlands.svg)

### Enclosed valleys

![Animated vector demonstration: enclosed valleys; illustrative states, not an experiment recording](assets/viewer/animation-enclosed-valleys.svg)

Animals may pass through the gates during playback; the inside/outside placement
rule applies to founders, not permanent confinement.

## Use PPO on the river map

```sh
.venv/bin/python -m wtf.cli environments/river_crossing_ppo.json --runs 10 --progress
```

Both species use small PPO actor-critic networks with 32 terrain inputs. World,
map, health, populations, reproduction, currents and swim/climb settings match
the Q river preset. Brains remain private per animal and champions remain
species/sex-specific. No saved weights are requested by this preset; later runs
chain the corresponding PPO champions by default.

## Select or edit a map

An environment can reference a project-relative map JSON:

```json
"terrain": {"map_file": "maps/river_crossing.json"}
```

Absolute map paths also work. On loading, the map definition replaces this
reference in the resolved configuration. Results and checkpoints embed it, so
replay/resume does not read the source map again or follow later edits. The map
files under [maps/](../maps/) are intended to be edited and committed.

A map contains `map_version: 1`, `name`, `width`, `height`, `rows` and `legend`.
Dimensions must match `world.width`/`world.height`. `rows` is a list of strings,
each exactly `width` printable ASCII characters; there must be `height` rows.
Each character names a legend entry. Its properties are:

| Legend property | Meaning and default |
| --- | --- |
| `elevation` | Height units from 0 to 100; default 0 |
| `blocked` | Impassable, vision-occluding obstacle; default false |
| `water_depth` | Relative depth from 0 to 10; default 0 (dry land) |
| `flow` | `[dx, dy]` current vector in cells per simulation step; default `[0, 0]`, each component between −4 and 4 |

For example, the river map uses `.`, `~`, `%` and `=` for land, ordinary river,
deep channel and shallow ford. A custom river legend entry can be:

```json
"~": {"water_depth": 1, "flow": [0.4, 0.75]}
```

Coordinates start at the top-left: positive x goes right and positive y goes
down. A cell cannot be both blocked and water. Map obstacles are combined with
`obstacles.explicit_cells` or scattered obstacles; use explicit/no additional
obstacles to retain designed gates. Extra scattered barriers can block routes.
Founders, resources and newborns spawn on dry, unblocked cells. Initial capacity
is validated against dry space; disconnected regions are intentional and need
not contain food or both sexes in every randomized run.

## Swimming and currents

Add `swim` to a species' `allowed_actions` to make it capable of swimming. Normal
`move_forward` cannot enter **or leave** water. A swim stroke moves one cell in
the facing direction and works only while in water or facing a water cell; turn
toward the river first. Other attempted uses are blocked. Maskable PPO removes
unavailable strokes from its distribution; other algorithms can attempt blocked
actions just as they can attempt blocked walking or missed attacks.

Both health and energy constrain swimming. A stroke requires:

- Health at least `swim_min_health × max(current_depth, destination_depth)`.
- Energy strictly greater than swimming plus uphill costs.
- An unblocked/unoccupied destination and a climb within `max_climb`.

Every animal already in water drifts after voluntary movement, including an
animal that cannot swim or is too weak to stroke. The vector is sampled at its
post-action cell for that step. Fractional movement accumulates independently
on x and y: a 0.25-cell component moves one cell every four steps, rather than
rounding away. A stroke and current can reinforce or oppose each other.

Fast currents are traced through intermediate cells, with seeded contention,
no following/swapping into occupied starting cells, no wall tunneling and no
diagonal corner cutting. Blocked integer displacement is discarded rather than
stored up into a later leap. Fractional remainder persists while in water and
resets on reaching land. Flow stops at the first dry cell; heading is unchanged.
A current can therefore wash an animal onto another bank without a second action.

## Species locomotion costs

Optional `species.<name>.locomotion` values control abilities and costs:

```json
"locomotion": {
  "swim_min_health": 18,
  "swim_energy_cost": 1.5,
  "water_energy_cost": 0.25,
  "drowning_damage": 2,
  "uphill_energy_cost": 1,
  "max_climb": 1
}
```

`swim_min_health` is absolute health, not a percentage. With a threshold of 18,
a depth-1 cell needs 18 HP, a shallow depth-0.5 cell needs 9 HP, and depth 1.6
needs 28.8 HP. Predators in the supplied terrain presets use threshold 25.

A successful stroke spends `swim_energy_cost × maximum touched depth`, plus any
uphill cost. Failed strokes incur no extra terrain movement charge; the existing
body `movement_cost` still applies to attempted walks/strokes. An animal ending
the step in water spends `water_energy_cost × depth` each step. If it lacks swim
ability, falls below the depth-adjusted health threshold, or runs out of energy,
it also takes `drowning_damage × depth`. Existing starvation damage can also
apply to an exhausted animal. Drowning is recorded as a separate death cause.

Moving uphill spends `positive elevation gain × uphill_energy_cost`, and a
single rise above `max_climb` is blocked. Costs are charged only to successful
moves and require energy to spare. Downhill movement has no extra cost or refund;
there is no falling-injury model. Currents respect climb limits and pay uphill
costs too. Cliffs can therefore be inaccessible from below while ramps permit
incremental climbs.

Omitted fields default to swimming health of half maximum health, stroke cost
1.5, water cost 0.25, drowning damage 2, uphill cost 1 and maximum climb 1.
Locomotion costs have no effect on flat environments without terrain. Parents
must be on land with a bounded dry route between them; reproduction cannot mate
across a river or through sealed obstacle corners. Newborn placement also respects
local cliff limits.

## Terrain observations and model compatibility

At top-k 1, flat observation V1 has a 20-feature base block; V2 appends 12 values below,
before configured history/scent/evidence. Fresh general consequences add 48
inputs to these V1–V5 numeric layouts. To keep strict legacy 20/32-input models
in a fresh run, explicitly disable population consequence learning and each
consuming brain flag, removing its scope and dependent auxiliary/late heads.
See [the explicit opt-out recipe](social-learning.md#fresh-defaults-and-explicit-controls).
Exact old resume keeps its captured settings.

| Indices | Meaning |
| --- | --- |
| 20 | Current water depth / 10 |
| 21–22 | Current flow x/y components / 4 |
| 23 | Current elevation / 100 |
| 24–25 | Forward water depth / 10 and elevation difference / 100 |
| 26–27 | Right water depth and elevation difference, same scales |
| 28–29 | Backward water depth and elevation difference, same scales |
| 30–31 | Left water depth and elevation difference, same scales |

Neighbor directions are relative to facing; flow components use world axes.
Scales are fixed across maps. The original neighbor-blocked features additionally
reflect normal walking's terrain restrictions in versions 2 and 3. Terrain maps require
version 2 or 3 on referenced templates; a version-2 controller on a flat world receives
zero terrain features. Fractional current carry is checkpointed body state, not
an additional observation feature.

PPO-family networks, Q/QR-DQN, GRUs, masks and MAPPO critics use the configured
input size. MAPPO still adds its separate 16 critic-only context values. Model
signatures record the version/input count and action order; incompatible saved
weights are rejected instead of being truncated or padded.

## Playback, metrics and storage

Restart the playback server after updating Python telemetry code, then refresh
the browser. The viewer shades elevation, labels occasional heights and draws river/current
arrows. Its inspector shows current height, water depth and flow; its observation
panel displays the actual feature count. Drowning uses the existing natural-death
animation, with recorded final coordinates after drift. Kill markers likewise
use recorded positions when supplied.

The dashboard adds swim attempts, current-driven cell moves, terrain energy
demand and drowning deaths per step. Whole-run analysis separates swim success
from walking success and accounts for terrain energy. Terrain CSV files include
a `drowning` column. Forced drift is not counted as a voluntary successful move.
These are physical/behavioral measurements, not proof of learned navigation.

ASCII geometry is stored once in recording configuration, not in every frame.
Replay chunks retain only dynamic bodies, events and fractional drift state.
Seeking still loads one chunk at a time. Checkpoints rebuild sparse terrain
lookups from their embedded map; GRPO trials share read-only static lookups while
retaining independent obstacles, bodies, random streams and learning state.

## Learning feedback

[Reward accounting](rewards.md) explains direct energy-demand and failed-action
penalties, alongside existing drowning, damage and death penalties. A blocked
climb or swim receives a failed-action penalty; normal attempt costs still apply.
Current drift is forced motion and cannot make a blocked voluntary action count
as successful.

For current energy-budget recommendations and their terrain-specific scope,
see [survival/reproduction calibration](calibration.md).

## Enclosed-valley starting layout

`environments/enclosed_valleys.json` now has one main rectangular enclosure. Its
outer wall spans x=8..31 and y=4..23 (inclusive), with three-cell-wide gates at x=8, y=12..14 and x=31, y=13..15.
Guard obstacles sit beyond the approach lanes so all three entrance cells remain accessible.
The elevated interior is accessible by one-unit climbs. The river is outside the
left wall, with a shallow ford. Small obstacles guard the gate approaches.

All 48 founding prey start strictly inside the wall; all 12 founding predators
start strictly outside. Initial food is split into exactly 30 inner-boundary
patches, 30 outer-boundary patches and 20 farther-away patches. Boundary food
is within two grid cells of the rectangle; diagonal exterior distance uses the
maximum x/y offset. All founder and food positions are distinct within their own
group, dry and unblocked. Food can share a cell with an animal, as before.

Edit the optional top-level placement object to change these choices:

```json
"placement": {
  "enclosure_bounds": [8, 4, 31, 23],
  "species": {"prey": "inside", "predator": "outside"},
  "resources": {
    "boundary_fraction": 0.75,
    "boundary_width": 2,
    "inside_fraction": 0.5
  }
}
```

Bounds describe the outer perimeter and do not create walls; paint matching
geometry in the map. `inside` and `outside` exclude the perimeter, including
gates, when choosing founders. List each configured species by its exact name.
Multiple species can share a side without overlapping their starting positions.

`boundary_fraction` is the share of all patches placed near the wall.
`inside_fraction` is the share of those near-wall patches placed inside. Counts
round to nearest integer, half upward; remaining patches are sampled farther
away on either side. Allocation is exact; insufficient dry zone/band capacity
raises a configuration error rather than silently moving animals or food.
Placement requires explicit obstacles, so capacity can be checked before a run.

These are initial conditions. Animals can use the gates and normal movement,
and newborns use the existing local birth rules. Resources regrow at their
chosen positions. No permanent species barrier or automatic reproduction was
added. Configurations without `placement` retain their original seeded spawning.
Saved checkpoints/recordings embed the geometry and placement configuration;
resuming never redraws or relocates bodies. New invocations use the edited map.
Changing enclosure geometry changes access, encounters and travel cost; reassess
calibration for the edited layout rather than carrying over ecological assumptions.

## Directional sight across water

The river and enclosed-valley presets set `species.<name>.body.water_vision_bonus`
to **3** for both species. This is an optional integer from 0 to 32; omission
or zero preserves the original sight rule. Dry maps receive no extension.

For each target, the existing line-of-sight ray counts water cells strictly
between observer and target. Its effective radius is:

```text
vision_radius + min(water_vision_bonus, intervening_water_cells)
```

Thus a one-cell river adds one cell of sight; three water cells can add three.
Prey retain normal radius 6 on dry rays and can reach at most 9 across water.
Predators retain radius 8 and can reach at most 11. This applies to food and
animal targets in any direction, not just where the animal faces. Walls still
occlude targets, including across water; start/end water tiles alone grant no
extension. Swimming ability and physical movement costs are separate.

The spatial query searches only out to the maximum possible radius, then filters
individual targets with their actual water allowance. Nearest accepted targets
still win. When enabled on a wet map, nearest-target offsets and distances are
normalized by `vision_radius + water_vision_bonus`, keeping existing feature
ranges. This changes input values but adds no inputs: flat/terrain observations
remain 20/32 features. Model shapes stay compatible; existing weights may behave
differently with the changed sight range and normalization. Saved configs without
the field retain old behavior during exact resume.

Each world caches ordered static water-ray counts in a bounded 2,048-entry LRU.
Dynamic target positions, deaths and resource depletion still invalidate spatial
results. Sight result keys include base radius and bonus, even if their sum is
unchanged. These caches are transient and reconstructed after checkpoint restore;
no per-frame water data or new replay fields are stored.

## Installed preset/map resources

Installed wheels bundle maintained presets and maps. Relative `map_file` paths
resolve from the working directory first, then bundled/project assets. Use an
absolute path for an unambiguous external map. Add shipped maps/presets to
`packaging_assets.json`; local exploratory JSONs remain excluded. See
[packaging and resource checks](packaging.md).

## Adjacent founder pairs

The per-species [`spawn.mode`](species.md#adjacent-founder-pairs) option can start
female/male founders on adjacent dry cells. It respects existing enclosure zones,
obstacles and walkable slopes. It changes neither terrain physics nor mating
radius, eligibility, consent or newborn placement.

The `land_bridge_collective_150` preset keeps the collective bridge setup with
`field_of_view_degrees: 150` for both species; use it to compare a narrower
forward cone with `land_bridge_collective` (180°). Other settings remain the same.
