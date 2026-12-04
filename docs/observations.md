# Animal observations

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Sensing handbook](learning/features.md) · [V7 layout](learning/v7-observations.md) · [Configuration](configuration.md)

Most maintained run presets use **V7 compact observations, history off and
blended scent**. The four-species `coastal_watershed` preset opts into
[V8 relationship observations](food-web.md#observation-version-8). Each animal receives its own fixed ordered vector before
choosing an action. More information does not force useful decisions, and
physical eligibility still governs action outcomes.

## Visible target slots

The diet-based categories below describe V1–V7. In V8, configured edible-animal
and threat lists determine the two animal groups for each observer; resource
permission and habitat determine resource access. Categories can overlap, and
a same-species mate is still sensed through its dedicated mating block.


![Current visibility, top-k selection and V7 packing](assets/diagrams/top-k-observation-pipeline.svg)

Visibility filters candidates before selecting the nearest k in each diet-based
category: resources, resource-eating animals and prey-eating animals. Distance
ordering uses stable authoritative insertion order for ties. A slot contains
forward, right and explicit presence; missing slots are zero-padded. Categories
are diet-based, not separate budgets for every named species.

```json
"observation_version": 7,
"observation_top_k": 4,
"movement_history_steps": 3,
"scent_observation": {"mode": "blended", "radius": 2}
```

This fragment explicitly opts into H=3; maintained presets use H=0.
These are brain-template fields. The world also needs `scent_trails`; the
[complete tutorial](tutorials/06-sensing-and-learning.md) supplies both sides.
k is a model capacity limit, not the size of the visible region. The native
selector and its fallback preserve the same visibility/ranking contracts.

## Input layout

For V8, see [the relational block order and four habitat cues](food-web.md#observation-version-8).
All earlier versions retain their own layouts; V8 is not a relabeling of old weights.


![V7 vector and current inspector components](assets/viewer/observation-v7.svg)

Use the [exact V7 block order, worked offsets and name enumeration](learning/v7-observations.md)
for model inputs. Food/prey/predator slots have three values each; movement
tracks have seven summary values; one blended scent channel has four values.
General/context evidence is optional and contains four values per configured
action per source. Physical trunk width differs from recorded width when late
placement is enabled.

## Optional same-species group geometry

Neural V7/V8 templates can opt into eight local group inputs through
`group_observation`. Visible exact-species peers supply a local center, mean
heading, nearest peer, capped density and presence. These cues let existing
movement/turn actions learn following; they do not force grouping or change
mating consent. The block is absent from maintained presets. See the
[configuration, normalization and compatibility contract](social-learning.md#optional-local-groups-and-learned-following)
and [local-group data flow](assets/diagrams/local-association.svg).

## Forward visual field

Fresh runs default to 150° for resource-eating animals (prey) and 210° for
prey-eating animals (predators). Defaults follow `diet`, including arbitrary
species names. Configure each species body explicitly to override it:

```json
"field_of_view_degrees": 150
```

Supported values are **150**, **180**, **210** and **360**. Fresh omission resolves to
150° for `diet: "resource"` and 210° for `diet: "prey"`; exact old checkpoint
restores retain 360° when their body omitted the field. The 150° option uses a ±75° forward cone. The 180° setting keeps targets in the front half-plane relative to the
animal's current heading, including both side boundaries and its own cell. The 210° setting covers ±105°
around heading: the full front half-plane plus 15° behind each side, leaving a
150° blind sector centered directly behind. Angular boundaries are included.
Turning changes the field immediately, even without movement. Radius, wall
occlusion, night-time range and the directional water bonus still constrain
sight. The water bonus cannot reveal a target outside the configured angular field.

Fresh aquatic species use [surface and stranding sight controls](food-web.md#aquatic-visual-cells)
through `habitat.vision`. Any dry target cell has an extra `land_radius` cap
(fresh default 2), whether the observer is in water or on land. Water-to-water
sight keeps normal configured range. A dry-ground observer additionally has a
`stranded_radius` cap of 2 for all targets and one globally nearest visible animal. Selection spans species/roles, with squared-distance/ID ties; resources
have separate slots. Mate/peer, GEP, tracking and social-neighbor inputs use that
identity budget, while physical masks and mutual mating geometry remain
independent of generic target selection. Normal range, heading and walls still
apply, including the radius cap; navigation/habitat danger and scent stay
available. Numeric normalization and vector width are unchanged. Captured
omission keeps ordinary sight; earlier captured vision objects missing
`land_radius` retain their previous land-target reach. Fresh loading fills that
field with 2 even in an explicit vision object. Legacy `water_only_vision: true` keeps its
water-target-only semantics and `false` keeps ordinary sight; do not combine
the legacy switch with `habitat.vision`.

This filters fresh food/prey/predator slots, visual mate/pair/consent cues and
local witnessed outcomes. Top-k remains a maximum per category; missing targets
are zero-padded. V7 target coordinates use the animal's forward/right frame. Changing the
visual angle does not change vector width or policy signature, although
perceived states do; the consequence export body contract still matters.
Personal movement memory can briefly retain an older rear sighting with fading
confidence; it never receives unseen new movement. Learned species knowledge is
also retained. Scent remains omnidirectional within its smell radius.

Own body state, immediate adjacent collision/terrain affordances and physical
action eligibility are not the visual target sensor. They retain their existing
rules for movement and terrain. Fresh reproduction separately requires mutual
current sight, independently of these general target slots. A mate outside
either parent's configured field cannot pass that gate; radius and consent
remain separate requirements. Captured legacy rules remain available.

The selected-agent board overlay shows the current forward sector. The inspector
radar shades the configured sector using the **recorded sample's heading**, which may
lag the current board. Both follow the viewer theme. Old recordings without the
setting retain their circular overlay. [Appearance examples](viewer-visual-reference.md#forward-vision).

`land_bridge_collective` explicitly keeps 180° for both species as a comparison
profile; `land_bridge_collective_150` retains 150° for both species. Ordinary
bridge presets use prey 150° and predator 210°. Compare
matching vision settings when attributing a learning effect. Existing compatible policy weights can transfer between fields,
but they must be evaluated under the new perception. The shared consequence
predictor's saved physical contract includes the species body, so 360° knowledge
exports are not silently imported into a different 150°/180°/210° body contract.

The `land_bridge_collective_150` preset keeps the collective bridge setup with
`field_of_view_degrees: 150` for both species; use it to compare a narrower
forward cone with `land_bridge_collective` (180°). Other settings remain the same.

The ordinary `seaside` preset explicitly selects 210° for predators and 150° for
prey, matching the diet-based defaults across common presets. This is the
requested modeling choice, not evidence of improved learning or ecological
outcomes. The named `seaside_150`, `seaside_150_v5`, `seaside_150_v6` and
`seaside_150_v7` controls retain explicit 150° for both species.

`seaside_150` applies 150° to both species and enables visible social outcomes,
both general and context consequence inputs, durable species/action totals and
private auxiliary consequence heads (coefficient `0.1`). Evidence is published
between episodes. It retains the ordinary `seaside` map, non-angular body/reproduction
settings and PPO update settings; its observation/model contract is larger.
Start fresh rather than loading weights from the earlier plain `seaside_150`
configuration. Brains remain independent. See [collective learning](social-learning.md).

```sh
.venv/bin/python -m wtf run seaside_150 --runs 5 --seed 100 --progress
```


## Observation version 7

For a complete walkthrough, read [V7 layout and worked offsets](learning/v7-observations.md),
[personal memory and scent](learning/memory-and-scent.md) and the
[configuration tutorial](tutorials/06-sensing-and-learning.md).

V7 is the current compact sensory default for maintained run presets and an
explicit option in custom configurations. V1–V6 remain supported;
V6 soft categories are not removed or relabeled. V7 changes the policy input
contract and needs matching fresh weights. It does not guarantee improved
survival or faster training.

![Compact V7 inputs and the actual late-adjustment inspector chart](assets/viewer/observation-v7.svg)

### Compact vector order

| Block | Width | Contents |
| --- | ---: | --- |
| Own state | 8 | Energy, health, heading x/y, four blocked flags |
| Food / prey / predator slots | `9k` | Three channels per slot: forward, right, presence |
| Terrain | 12 | Depth, flow forward/right, elevation, adjacent depth/climb |
| Mating and consent | 12 | Existing numeric cues, excluding mate distance |
| Immediate opportunities | `O` | Only configured attack/eat/swim actions |
| Movement summaries, if enabled | `14k` | Seven channels per prey/predator-role track |
| Scent, if enabled | `4C` | Four channels per configured anonymous channel |
| Local witnessed outcomes, if enabled | 24 | Six groups × confidence/harm/feeding/birth |
| General consequences, if enabled | `4A` | Configured actions, stable order |
| Context consequences, if enabled | `4A` | Configured actions, stable order |

`k` is top-k, `A` is the species' configured action count, `O` is its number of
attack/eat/swim actions, and `C` is scent-channel count. Derived distances can be
reconstructed from coordinates, with possible last-bit floating-point differences.
Presence, heading, readiness and pair flags remain explicit. General/context
knowledge for a temporarily masked action stays present; only permanently
unconfigured actions are omitted. Local outcomes and both consequence sources
remain separate, with their own confidence. No new hidden-world information is
introduced.

`observation_actions` is resolved from the exact species' ordered
`allowed_actions` during validation and stored in model signatures and recording
metadata. An explicit list must match. V7 species sharing a brain template must
use identical ordered action lists; use separate templates otherwise. Animal
weights remain independent even when a template is shared.

### Movement summary and scent bearing

A track contains last-known forward/right position, overall trend velocity
forward/right, freshness, visible-now and motion reliability. Velocity uses the
oldest/latest available personal sightings over their elapsed steps. Reliability
combines sighting coverage and path straightness; it is not a calibrated
probability. Missing tracks are zero. No unseen positions are extrapolated.
Historical sightings are retained internally for the configured window, but
individual lag coordinates are not delivered to the brain or stored in V7 inputs.
The inspector shows a summary, not a reconstructed observed path.

Each scent channel is `[direction_forward, direction_right, strength, freshness]`.
Direction is a unit bearing to the strongest reachable **off-cell** dry patch;
the current cell is excluded because the observer's fresh deposit would otherwise
dominate. Own older traces remain. Blended contributions at a patch add with a
cap of one; freshness is the freshest contributing deposit's remaining lifetime.
Ties prefer freshness, then squared distance, then stable cell order. Obstacles
and water constrain dry-cell reachability. No patch gives four zeros. Separated
legacy channels remain configurable; V7 also summarizes each of them in four
values. A single-source patch can have equal strength/freshness; mixtures can
separate them. Alternative scent directions are deliberately lost. A bearing is
not a route around an obstacle and carries no animal identity or exact distance.

### Algorithm support for V7 and consequence handling

GEP has a separate [direct fuzzy-scene contract](gep.md#compact-geography-aware-scenes):
all currently visible animals contribute named-species and interaction-role
summaries. Its vector width follows configured bands/directions/species, and
scene mode rejects `observation_top_k`. GEP uses no neural consequence adapter.

All fourteen neural learners support compact V7/V8 and both consequence routes in Python
and the native CPU engine. Fresh V7/V8 consumers use the **late route** by default:
physical/sensory values enter the main network, and saved consequence evidence
reaches a private output adapter. The full recorded observation still includes
both blocks. The historical **input route** remains an explicit configuration.

| Algorithm | How the late branch is trained and used |
| --- | --- |
| `ppo`, `maskable_ppo` | Final-policy clipped objective; the KL gate rejects actor and adapter together. Masked PPO masks after adjustment. |
| `a2c` | Final categorical policy gradient; private adapter and actor update on the same rollout. |
| `reinforce` | Discounted episode policy gradient through the adjusted distribution. |
| `grpo` | Adjusted trial probabilities, frozen reference adapter, clipped group loss and KL rejection. |
| `recurrent_ppo`, `lstm_ppo` | Physical-only recurrent inputs; stored evidence adjusts the output during sequence training and BPTT. |
| `mappo` | Local physical actor plus late adjustment; physical critic with the existing 16-value privileged context. |
| `trpo` | Adapter parameters participate in the Fisher product, conjugate-gradient solve and KL-constrained line search. |
| `q_network`, `dqn` | Adjusted Q predictions and independently synchronized target adapters enter the TD target. |
| `ddqn` | Adjusted online scores select the next action; the matching target adapter evaluates it. |
| `qrdqn` | One action residual shifts all its quantiles; their derivatives sum into that action's adapter row. |
| `discrete_sac` | Final actor distribution drives entropy-aware actor loss and soft targets; twin critics retain physical inputs. |

The specialized `late_ppo_batch` minibatch kernel still applies to ordinary and
masked PPO only; the complete native CPU engine supports every row above. This
does not imply universal CUDA support. Python CUDA excludes late heads; native
CUDA supports the physical dense minibatch portion for late PPO/masked-PPO
without auxiliary heads and DQN/DDQN, retaining adjustments/gradients on C++ CPU.
See [GPU eligibility](cuda.md#native-c-session-with-optional-cuda-math).
The Python dispatcher keeps late jobs on CPU and rejects an all-late population;
native late eligibility follows the supported learner table rather than
skipping its adjustment. See [CUDA routing](cuda.md#gpu-and-cpu-responsibilities).
Auxiliary outcome heads remain a separate PPO/masked-PPO capability.

<a id="opt-in-late-consequence-policy"></a>
### Default late consequence policy

![Physical and evidence branches combine at action scores, with learner-specific training and target ownership](assets/diagrams/v7-late-consequence.svg)

Fresh V7 brains with consequence observations enabled resolve an omitted adapter
to `"late_consequence": {}`. Its optional `max_adjustment` defaults to 2. To keep
consequences as main-network inputs, set `"consequence_integration": "input"`
and remove `late_consequence`. For example, after loading a current preset:

```python
for template in config["brains"].values():
    if template.get("observation_version") == 7 and template.get("consequence_observation"):
        template["consequence_integration"] = "input"
        template.pop("late_consequence", None)
```

Setting `consequence_integration` to `late` requires the adapter after fresh
normalization. Input mode forbids an adapter. Raw validation and exact captured
restore do not apply fresh defaults: old absent adapters keep their original
full-input networks. Warm-start signatures distinguish routes; no existing
weights are padded, truncated or silently reinterpreted.

With the adapter, all configured local/general/context evidence bypasses the
physical actor/critic trunk. Each action's bounded residual uses
confidence-weighted harm/feeding/birth rates, conditioned on a constant, hunger,
health deficit and reproduction readiness. Each animal owns its learned arrays
and training state. Zero-initialized adapters start neutral; the physical
network still supplies predictions. No fixed utility coefficient forces safety,
feeding or reproduction to win. Physical-only critics are a modeling choice,
not a claim of equivalent learning to the earlier input route.

Categorical learners sample and train against the **final adjusted distribution**;
value learners use adjusted scores and matching target/reference state. Evidence
in rollout/replay samples remains the evidence observed then, never a newer live
lookup. Masks stay separate. TRPO accepts or rolls back the full adjusted policy;
PPO-family KL gates reject both branches together. Auxiliary PPO outcome heads
remain optional. See [training performance](performance.md#v7-late-adapter-training-batches)
for the existing fused-PPO benchmark and the scope of newer metadata reuse.

### Preset and measured layout sizes

```sh
.venv/bin/python -m wtf run seaside_150_v7 --runs 5 --seed 100 --progress
```

The preset uses ordinary PPO, movement history off, blended scent and
both consequence scopes, with evidence published between episodes. It inherits
the current seaside geography and reproduction configuration. Its normal
recording selection retains the last two episodes; set `--record-last-episodes -1`
to record all scheduled episodes.

| Current preset | Prey recorded / trunk | Predator recorded / trunk |
| --- | ---: | ---: |
| `ppo` | 104 / 64 | 155 / 127 |
| `seaside_150` (late evidence + auxiliary) | 177 / 65 | 216 / 128 |
| `seaside_150_v7` (late evidence + auxiliary) | 177 / 65 | 216 / 128 |

These current preset widths use H=0. The opt-in H=3 teaching figure retains
219/356 recorded values and 107/268 trunk values for that explicit history
configuration. These are layout widths, not timing or ecological results. All 177/216
values remain available in sampled replay diagnostics; only 65/128 enter the
base network when late adjustment is enabled. Saved brains include the private
adapter weights; recovery additionally includes its optimizer state. Birth,
crossover, rare mutation and warm starts preserve the new parameter block without
sharing arrays. Old artifacts do not require conversion.


## Runtime and playback

Multi-target selection reuses the world's spatial buckets and visibility cache.
Candidates inside the maximum radius are distance-sorted; sight checks stop
when k visible targets have been found. The original native nearest-target path
remains available for k=1; the optional [native top-k selector](native-top-k.md)
fuses multi-target ranking and sight filtering for recognized world callbacks.
Final feature arithmetic remains Python, and custom callbacks or older/missing
extensions use the reference selector.

One result per observer and category is retained, keyed by position, target
bucket revisions, radius, k and directional range settings. Moves, births,
deaths, food-presence changes, obstacle edits and visibility implementation
changes invalidate relevant results. Derived caches are world-local, omitted
from checkpoints and rebuilt on restore. They are not shared mutably by GRPO
trial worlds. Higher k increases inputs, training memory and observation work;
workload-specific measurements are in the native selector guide.

Replays still store world frames/events/diagnostics in the existing binary chunk
format. They do not store a separate observation vector for every animal per
frame. Playback and chart interfaces do not need a format change.

The [visual inspector](recording.md#visual-agent-inspector) draws current sight on
the board and the recorded input slots in a radar, alongside probability/Q bars
and bounded prediction-sample history. The observation and prediction timestamps
are shown separately from the current body/frame.

## Visible consent

V7 includes own readiness, observed mate readiness, pair opportunity and local
consent signals. These do not grant permission to reproduce. Both parents still
need active consent and must satisfy the [mating gates](mating-intent.md) and
[current input contract](mating-observations.md).

<a id="optional-collective-and-consequence-inputs"></a>

## Collective and consequence inputs

Use [the consequence pipeline](learning/consequence-pipeline.md) for local
witnesses, general/context tables, publication timing, auxiliary prediction and
late policy routing. General species/action inputs and persistent totals are
fresh defaults independent of observation version. Local witnesses, context/both
scopes and auxiliary objectives remain explicit choices; fresh V7 uses late
routing. Exact old restores retain captured settings. See [fresh defaults and opt-outs](social-learning.md#fresh-defaults-and-explicit-controls).

## Historical contracts

<a id="observation-version-5"></a>
<a id="observation-version-6"></a>
<a id="what-changed-from-v5-to-v6"></a>
<a id="reading-the-memberships"></a>
<a id="v6-input-layout"></a>
<a id="soft-category-configuration"></a>
<a id="width-storage-and-private-auxiliary-learning"></a>

Earlier numeric/soft layouts and their visuals are kept in the
[archived observation reference](archive/observation-layouts.md) and
[archived inspector views](archive/sensory-viewer.md). They remain valid for
matching saved artifacts or explicit comparison settings. Do not relabel old
weights or infer current preset defaults from those pages.

### Ready-mate target selection

Current fresh runs select the nearest mutually visible, personally eligible
opposite-sex conspecific for existing mate slots. Mutual sight uses each
current body's range, heading-relative field, water credit and wall ray.
`reproduction.require_mutual_visibility: false` or captured legacy omission
retains one-way visible mate selection. The physical reproduction mask and
final birth gate check mutual sight independently of target top-k slots. Captured legacy omission or explicit
`reproduction.mate_observation: "nearest"` retains nearest-any-readiness behavior.
Optional `reproduction.mate_observation: "consenting"` prioritizes personally
ready mates with observed active intent, then distance and ID; it falls back to
the nearest ready mate when no visible intent is active. It reveals no future
choice and does not grant consent. `eligible` remains the fresh default.
No dimensions change; local physical pair opportunity remains distinct from a
prospective visible target. See [mate-seeking and feedback](lifecycle.md#learning-to-seek-a-ready-mate).
