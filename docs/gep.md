# GEP — General Experience Policy

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Learning hub](learning/index.md) · [Algorithms](algorithms.md) · [Configuration fields](configuration-reference.md)

GEP is a non-neural policy that chooses actions by matching the animal's current
compact state to retained experience. It has no dense network, neural weights,
optimizer or backpropagation. Each animal owns its personal case memory and
exploration RNG. A separate bounded bank contains same-species experience.

![GEP compresses sensed state, matches cases per action and learns into selective personal and species memories](assets/diagrams/gep-policy.svg)

[Open the complete light/dark diagram](assets/diagrams/gep-policy.svg).
It describes data ownership and computation, not measured animal performance.
Regenerate it with `python -m work.build_gep_docs`.

## Try the maintained preset

The `gep` preset uses the four-species coastal watershed, blended scent and GEP
scene observations. It is a supported starting configuration, not evidence that
case matching improves survival or reproduction over another learner.

```sh
.venv/bin/python -m wtf run gep --runs 5 --steps 1500 --seed 100 --progress

# Optional compiled CPU engine; build explicitly before selecting it.
.venv/bin/python -m work.build_native_engine
.venv/bin/python -m wtf run gep --engine cpp --runs 5 --steps 1500 --seed 100 --progress
```

The JSON is [`environments/gep.json`](../environments/gep.json). Existing neural
presets keep their algorithm choices. GEP runs on the Python reference engine
and capability-17 C++ CPU engine; it does not have a CUDA training path.

For the separate two-species seaside mixed-policy setup, the
[local PPO-prey/GEP-predator survival profile](calibration.md#seaside-ppo-preygep-predator-survival-profile)
recommends explicit age-combat settings. It does not change this four-species GEP
preset, the default matching weights or the return horizon.

## Compact, geography-aware scenes

A GEP scene summarizes current sensed relationships rather than allocating a
fixed target slot to each individual. It considers **all currently visible
animals**, subject to the existing field of view, line of sight, day–night range
and directional water visibility rules. Aquatic
[`habitat.vision`](food-web.md#aquatic-visual-cells) limits dry target cells to
`land_radius` (fresh default 2) from either surface, preserving normal
water-to-water reach. While stranded it also caps all sight at radius 2 and
animal inputs to one globally nearest visible identity across named-species/
role summaries and sensed blockers. Resource slots
are separate; physical navigation danger and smell remain available. Captured
legacy water-only settings retain their earlier semantics. It does not reveal hidden animals,
private rewards or unseen movement. Species identity and configured food/threat
relationships determine the summaries; the policy still decides whether to
approach, attack, flee, compete, mate or ignore.

Enable the direct scene encoder with a brain's `gep_scene` block. Its `species`
list contains every configured species exactly once in a stable order. The
vector width stays fixed for that model; adding a species or changing band or
direction counts requires a compatible new signature.

| Scene block | Width | Meaning |
| --- | --- | --- |
| Self state | 5 | Hunger, health, maturity, cooldown and reproductive readiness |
| Local geography | 4 | Water depth, relative current components and elevation |
| Movement | `6D` | Per relative direction: passability, effort, habitat danger, peer blocker, edible blocker and threat blocker |
| Interaction roles | 18 | Six overlapping roles, each with relative forward/right bearing and pressure: food, edible animal, threat, peer, mate and competition |
| Named-species abundance | `S × B` | Fuzzy visible counts for each species and distance band |
| Scent, when enabled | 4 | Relative direction, strength and freshness |

Here `D` is `movement_directions` (4 or 8), `S` is the configured species count
and `B` is `distance_bands` (1–4). The total is:

```text
9 + 6D + 18 + S×B + (4 when scent is enabled)
```

Four species, four directions, two bands and scent produce **63 values**. Eight
directions and four bands produce **95 values** for the same species/scent
configuration. Eight-direction summaries describe neighboring route geometry;
they do not add diagonal movement actions to the animal's action menu.

These figures describe compression of a variable local scene. They do not mean
every GEP configuration is narrower than a legacy nearest-only observation.
More species and bands carry more information and also cost more memory/matching
work.

Physical passability remains an eligibility fact; continuous values summarize
pressure, effort and abundance. An animal can be both edible and threatening,
and a same-species animal can be a potential mate and competition. Directional
averages can cancel when groups lie on opposite sides; nonzero pressure retains
that group's presence. These aggregates intentionally lose individual identities
and exact target coordinates.

Distance memberships overlap, so an animal moving between bands changes the
summary smoothly. Weighted band mass is saturated as:

```text
fuzzy abundance = band mass / (band mass + abundance_scale)
```

The result is a bounded abundance cue, not an exact integer count or a calibrated
probability. Motion blocker categories use visible animals; their labels do not
reveal an unseen blocker's species. Mate cues describe potential eligibility and
never bypass configured maturity, health, proximity, mutual visibility or consent
requirements for an actual birth.

### Configure a brain

This template assumes the named species and enabled root scent field from the
bundled GEP environment. For another world, update the ordered species list and
reference the template from the desired species' `brain` field.

```json
{
  "type": "gep",
  "observation_version": 8,
  "consequence_observation": false,
  "movement_history_steps": 0,
  "scent_observation": {"mode": "blended", "radius": 2},
  "discount_factor": 0.99,
  "exploration": {
    "initial": 0.2,
    "minimum": 0.03,
    "decay_per_decision": 0.999
  },
  "gep_scene": {
    "species": ["grazer", "forager", "fish", "bird"],
    "distance_bands": 2,
    "movement_directions": 4,
    "abundance_scale": 2
  },
  "gep": {
    "capacity": 128,
    "shared_capacity": 512,
    "neighbors": 5,
    "metric": "weighted_euclidean",
    "return_horizon": 16
  }
}
```

Scene mode rejects `observation_top_k`: its species/role summaries use all
currently visible animals. Omitting `gep_scene` retains the GEP V7/V8 numeric
projection path, which collapses configured target slots and scent channels.
That path still depends on its captured top-k contract. It is not the same input
layout as a direct fuzzy scene.

## Match and choose an action

For each currently available action, GEP independently retrieves up to
`neighbors` cases from personal memory and up to that many from its species bank.
A common movement action cannot crowd a rare action out of one global top-K.
Physical masks still reject impossible choices; stored knowledge for those
actions remains in memory for a later eligible state.

Matching is configurable:

| `metric` | Calculation and tradeoff |
| --- | --- |
| `weighted_euclidean` | Root mean squared feature distance with group weights; preserves magnitude differences |
| `cosine` | Weighted angular difference; proportionally scaled states can look alike |
| `hybrid` | Mean of weighted Euclidean and cosine distances |

Group weights cover `internal`, `food`, `threat`, `mating`, `geography`, `scent`
and `neighbors`. Unspecified group weights are 1. Within each present group,
the configured weight is divided by its number of feature axes. Adding named
species, distance bands or movement directions therefore does not automatically
make the larger block dominate matching. At least one applicable group and one
experience source must retain positive influence.

For each retrieved case, the influence is:

```text
similarity = exp(-0.5 × (distance / bandwidth)²)
freshness = 0.1 + 0.9 × 2^(-age / recency_half_life)
weight = similarity × freshness × sample count × source weight

action estimate = sum(weight × mean observed return) / sum(weight)
```

`personal_weight` and `species_weight` are the source weights. The estimate uses
positive and negative returns; it does not select only successful examples.
With no effective evidence the action estimate is zero, which is an unknown
baseline rather than proof of safety. Greedy choice takes the highest estimate
among available actions. Training's epsilon exploration occasionally chooses
another available action; evaluation does not update memories.

Scores are expected observed returns, **not action probabilities**, a value
network or causal proof that the chosen action produced every later outcome.

## Learn from completed outcomes

Each selected action opens a bounded observed-return window. Subsequent rewards
are discounted by `discount_factor`. The case is learned once its
`return_horizon` completes, or when death/time-limit completion closes the
remaining window. There is no neural bootstrap target.

The owning animal updates its personal memory. Completed samples are then
published once to the species bank after the step's private learning has
finished. Shared knowledge contains completed experience, not another animal's
live policy, pending window or optimizer. Species do not exchange case banks.
This is a computational population-learning mechanism, not a claim of biological
remote sensing.

The species query excludes provenance already present in the animal's personal
memory, including inherited origins. This deliberately conservative exclusion
avoids counting the same experience twice. It can also omit other cases from an
already represented origin; it is not exact per-sample leave-one-out estimation.
Origin metadata is bounded by retained cases, not an unbounded lifetime ledger.

GEP's shared publication is separate from neural `consequence_learning` timing.
GEP sets `consequence_observation: false`; neural late adapters, auxiliary heads,
local-witness blocks and movement-history inputs are not accepted for this
policy. It learns from the ordinary configured environmental rewards without
changing world physics or enforcing an automatic fear/feeding/reproduction rule.

## Retain significant experience without a fixed expiry window

Personal memory retains at most `capacity` prototypes; each species bank retains
at most `shared_capacity`. A prototype stores compact state, action, return mean,
return variance accumulator, sample count, last-seen update, significance and
origin. A sufficiently close same-action, same-origin sample merges into an
existing prototype instead of storing another trajectory.

When capacity is exceeded, a deterministic score considers:

- **Significance:** the largest absolute observed return, including severe failure.
- **Novelty:** distance-based distinction relative to the incoming case.
- **Evidence:** how often the prototype has been confirmed.
- **Recency:** a gradually decreasing freshness term.

When the budget can hold at least one case per represented action, eviction
protects the last prototype for each such action and removes the lowest-scoring
eligible case with deterministic tie-breaking. This keeps frequent high-magnitude
outcomes from erasing all experience of a rarer action, such as reproduction.
It preserves already observed actions; it does not fabricate evidence for an
action the animals have never tried.

If distinct represented actions exceed the capacity, the ordinary global
priority rule applies because complete action coverage cannot fit. Choose a
capacity at least as large as the action menu when retaining one case per action
is required. This protection does not guarantee coverage of every context or
origin. The novelty term remains a bounded insertion-time heuristic, not a
globally optimal diversity guarantee. A rare hazardous case can outlive many
routine cases, but no individual prototype is guaranteed permanent retention.

`recency_half_life` measures **completed case updates in that bank**, not
simulation ticks or wall time. A species bank can advance faster when more
animals contribute. Recency decreases influence without forcing every case to
expire; `return_horizon` controls reward attribution and does not expire memory.

| Control | Default | Purpose |
| --- | --- | --- |
| `capacity` / `shared_capacity` | 128 / 512 | Bound personal/species prototype counts |
| `neighbors` | 5 | Independent top-K per action/source |
| `bandwidth` / `merge_distance` | 0.35 / 0.08 | Similarity weighting and prototype merge tolerance |
| `recency_half_life` | 2000 | Gradual age scale in completed case updates |
| `personal_weight` / `species_weight` | 1 / 1 | Relative evidence-source influence |
| `significance_weight` / `novelty_weight` | 2 / 1 | Retention importance and distinction |
| `evidence_weight` / `recency_weight` | 0.25 / 0.25 | Retention confirmation and freshness |
| `return_horizon` | 16 | Maximum observed-reward credit window |
| `diagnostics_matches` | 3 | Bounded sampled match summaries per action/source |

## Inheritance, saved brains and exact recovery

Children receive independent, bounded learned memories assembled from both
parents; pending reward windows, exploration RNGs and training counters restart.
Identical ancestral rows are not counted twice during merging. Parent case ages
are preserved. Neural weight mutation is skipped because GEP's evidence is not
a weight genome.

Champion archives contain the selected animal's **private case memory** and model
contract. They do not duplicate a full species bank into every model. A compatible
champion warm start carries private learned cases, with new lifetime training
state. It does not implicitly restore every species' collective history.

Exact experiment checkpoints additionally retain each private pending window,
RNG/counters and the shared bank once per species. Episode continuation retains
that shared knowledge. Model signatures include algorithm, actions, scene or
projection contract and matching configuration; neural weights, different widths
or a reordered species list cannot silently initialize the model.

GEP stores scalar case statistics with FP64 arithmetic/storage. This is separate
from neural FP32 parameter storage; it does not require a neural precision rollout.
Existing replay/model codecs remain in use. Native GEP execution requires a
capability-17 engine; rebuild rather than loading a stale native library.

## Inspect replay and saved-memory predictions

Select an animal in the replay and open **Agent inspector** or **Watch animal
brain**. GEP shows compact inputs, expected-return scores, retained-memory sizes
and bounded matched-case summaries. It does not fabricate neurons, hidden
activations, gradients or neural routes.

The saved-brain input playground accepts compatible archived GEP memory and
input edits. Direct-scene input views use grouped aggregate bars rather than
inventing individual locations on a radar. Archived explanations use that
champion's private bank; the live
species bank is not silently reconstructed from a champion. Differences from
an actual replay prediction can therefore reflect missing shared knowledge or a
different archived animal, not broken replay. Recorded physical action masks are
held fixed during what-if edits; edits do not resimulate the world.

Replay capture stores sampled compact explanation summaries, not full memory
banks in every frame. Direct-scene samples reuse their existing feature vector;
the viewer derives labels from static layout metadata instead of repeating that
vector and its labels in each matching summary. `diagnostics_matches` and the normal diagnostic cadence
bound this extra capture. Playback still reads one saved episode/chunk at a time;
seeking never learns or changes retained cases.

## Cost and interpretation limits

Matching scans bounded retained cases and selects a small top-K; it is not an
approximate nearest-neighbor database. Native memory keeps a derived action-to-row
index so matching and same-owner merge searches visit only the requested action's
cases, preserving global row order for deterministic ties. Append, eviction,
restore and parent merge maintain the index; checkpoints contain cases, not this
runtime index. Action-coverage checks reuse the same bucket sizes instead of
building a second count map. Retention evaluates each eligible victim's priority
tuple once per trim, without a persistent priority cache or a changed eviction
rule. Shared matching borrows the existing excluded-origin set (or one immutable
empty set) instead of copying it per action; origin exclusion stays unchanged.

The compiled projection is immutable and reused. Native cases and fresh pending/
publication queues use typed vectors/scalars. The native session publishes
completed samples directly to the borrowed species bank after private learning,
without encoding a generic `Value` and parsing it back per sample. The existing
`Value` drain/fallback remains callable. Checkpoint/export boundaries construct
the same envelopes; previously accepted native numeric forms and row/queue order
remain recoverable, including untouched legacy encodings. This does not widen
validation or change return horizons, publication order, private ownership,
model signatures, schema or capability requirements. Python GEP remains the
independent reference implementation. See [measured native buffer work](performance.md#native-gep-queues-and-action-indices).

A non-neural policy is not automatically faster or smaller than every
small network; capacity, feature width, population and capture cadence matter.

The reproducible `python -m work.benchmark_gep` helper compares exact full-sort
lookup with bounded top-K lookup, including temporary Python allocations. It
measures matching only, not end-to-end training or total process/GPU memory.
Any retained performance claim must name its actual workload and baseline.

Similar observations can still hide different future outcomes. A compact state
loses individual detail, finite memory forgets cases, cosine ignores some magnitude
differences, and the world changes as both species learn. Use matched seeds and
frozen evaluation before interpreting survival or reproduction as improvement.
