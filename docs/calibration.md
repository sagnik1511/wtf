# Current calibration and tuning decisions

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Project-wide experimentation decisions](experimentation.md) track adopted, optional, unproven and retired approaches.

[Configuration](configuration.md) · [Rewards](rewards.md) · [Geography](geography.md) · [Evaluation](evaluation.md)

This guide records the current recommended settings and their supported scope.
Update a recommendation when evaluation supports a better choice; keep campaign
logs, individual run identifiers, observation tables and rejected candidates out
of this guide. This is a living decision reference, not a chronological history.
Environment JSON remains authoritative for the settings actually used.
See the [biological feature decision register](biological-feature-decisions.md)
for additions to leave disabled, limited benefits and retirement criteria.

## Coastal watershed energy profile

The four-species `coastal_watershed` preset uses a 1,500-step horizon, 480
resource patches (160 aquatic and 320 dry) and routine per-species costs of
`living_cost: 0.04`, `movement_cost: 0.1` and competition `energy_cost: 0.1`.
Habitat multipliers still apply, including the bird's 1.5× movement multiplier;
these costs do not replace swimming, elevation, reproduction or stranding costs.

This profile provides broader food coverage and leaves more energy after routine
movement/challenges for feeding, maturity and reproduction. Matched-seed checks
support better birth/persistence opportunities for the non-aquatic species in
this setup, without establishing long-term coexistence, better learned policies
or a general calibration for other maps. Fish stranding remains unresolved:
aquatic animals can enter dry cells and incur progressive harm, so additional
food and a smaller routine budget do not by themselves solve aquatic survival.
Keep the current A2C learners, V8 inputs, health/aging rules, mating gates and
map geometry when comparing this energy profile; their behavior is a separate
question. See [the configured species and habitat rules](geography.md#coastal-watershed-with-four-species).

Keep forager `attack_damage: 7` for the survival-oriented starting profile.
Higher damage is a hunting-pressure control, not a demonstrated learning
improvement. Matched fresh-A2C checks at the same 1,500-step horizon found that
14 increased kills without improving forager reproduction or final population;
25 increased kills more strongly in the smaller comparison but reduced grazer
recruitment and persistence. Treat these as optional hunting-focused variants,
not a replacement for the current ecological balance. Keep the improved food
and routine-energy budget fixed when evaluating damage, and assess prey
replacement alongside kills before promotion. Bird hunting remains constrained
by fish survival; forager damage does not resolve that separate bottleneck.

## GEP matching and return-window tuning

Keep uniform GEP group weights and `return_horizon: 16` as the general starting
point. For the four-species coastal watershed with captured legacy aquatic
`water_only_vision: true` (not the new land-target/stranded `habitat.vision` defaults),
stronger matching weights are a useful **optional recruitment control**, not a
replacement for the current defaults:

```json
{
  "gep": {
    "group_weights": {"internal": 4, "geography": 4},
    "return_horizon": 16
  }
}
```

The tested treatment applies these settings to all four GEP templates together.
Three matched fresh ten-episode training chains at 1,500 steps per episode found
higher pooled terrestrial birth rates and higher final forager populations in
every chain. However, grazer recruitment reversed sharply in one chain, bird
benefits were not uniform and aquatic populations still went extinct. Do not
infer the effect of changing only one species from this community-wide treatment.
Longer training and frozen-policy evaluation remain necessary before promotion.

`internal` weights both hunger and health; `geography` includes habitat, movement
and competition cues. These are existing feature groups, not isolated hunger or
water-suitability coefficients. The weights affect similarity matching, not
rewards or action logits. See [GEP matching](gep.md#match-and-choose-an-action).

Increasing only `return_horizon` from 16 to 64 improved forager hunting in the
pooled comparison, but reduced bird recruitment and shortened fish lives in all
three matched chains. Do not use that longer window as a general aquatic-survival
calibration. Neither treatment established sustained fish reproduction or
coexistence. Changing GEP matching/credit settings changes its saved-model
contract; use fresh compatible memories and preserve original checkpoints.

### Aquatic founder placement

Keep adjacent opposite-sex fish founders as the coastal starting control. This
is already configured in the GEP preset; adding it again is not a new treatment.
Starting adjacent does not guarantee that both animals remain alive, healthy
and mutually visible at maturity. Water-interior placement can extend founder
survival without improving recruitment and is not an adopted calibration or a
supported JSON spawn mode. Keep it local when testing, preserve stranding/vision/
mating rules, and assess joint adult readiness and offspring survival rather than
lifespan alone. See the [matched-placement decision](biological-feature-decisions.md#aquatic-founder-placement).

## Seaside PPO-prey/GEP-predator survival profile

For a two-species seaside world with ordinary PPO prey and GEP predators, use
age-scaled hunting/competition damage as the current **survival-oriented local
starting profile**. This recommendation applies to the 40×28 seaside geography
and a 1,500-step horizon. It is separate from the four-species coastal GEP
matching profile above and does not change bundled presets or global defaults.
It requires current source; C++ execution additionally requires native capability
20. The published 0.1.0.16 package does not include age-combat support.

| Setting | Prey | Predator |
| --- | --- | --- |
| Controller | Ordinary PPO, `[16]` hidden units | GEP direct V8 scene |
| Learning control | Base rate 0.001 × species multiplier 0.5 = **0.0005** | Case matching; no neural learning rate |
| Initial population / cap | 64 / 96 | 6 / 24 |
| Maximum health / energy | 40 / 100 | 55 / 120 |
| Initial energy | 60 | 80 |
| Living / movement cost | 0.1 / 0.1 | 0.15 / 0.2 |
| Vision radius / field | 10 / 150° | 8 / 150° |
| Independent combat maturity | **200 steps** | **150 steps** |
| Health-senescence onset | 650 steps ±20% | 900 steps ±20% |
| Health-decay increment | 0.0002 | 0.0002 |
| Reproduction maturity center | 300 steps ±10% | 100 steps ±10% |
| Reproduction cooldown center | 225 steps ±10% | 200 steps ±10% |
| Mating radius | 2 cells | 3 cells |
| Breeding-health threshold | Strictly above 32 | Strictly above 44 |

Both species use `birth_damage_multiplier: 0.25`,
`senescent_decline_per_step: 0.001` and `minimum_damage_multiplier: 0.25`
inside `aging.combat`, with the explicitly separate combat maturity ages above.
This gives weaker juvenile damage, full prime-age damage, and gradual decline
after each animal's private health-senescence onset. It scales hunting and
competition damage; contest winner strength and effort are unchanged. See the
[age curve, complete JSON and overlap rules](lifecycle.md#optional-age-scaled-hunting-and-contest-damage).

Retain predator **base** attack damage 40, attack cost 0.25 and kill energy 80,
subject to the 120-energy cap. Base damage is not effective damage at every age:
a newly born predator deals up to 10 before target-health limits. Keep resources
at 80 patches, capacity 20, initial quantity 10 and growth 0.1 per step.
Both parents still need reciprocal visibility and consent, a dry eligible route,
at least 30 energy and the configured health/cooldown gates; each pays 10 energy
per birth. Preserve the existing youth-drive and safe-intent windows.

Use preference competition with threshold 0.5, score temperature 1, base damage
5 and effort 1. Food/path claims remain enabled, aggression-only fights are off,
and the action menus omit `challenge`. Relative scores are not comparable hunger
units; see [preference resolution](competition.md#optional-preference-based-contests).

Retain GEP personal/shared capacities 128/512, five matching neighbors,
`weighted_euclidean`, uniform group weights, discount 0.99 and a 16-step return
horizon. The direct scene orders species as `["prey", "predator"]`, with two
distance bands and four movement directions. Its physical action masks and
personal/species case memories remain part of this profile. Prey PPO retains
V7 top-k 3, social/group inputs, auxiliary coefficient 0.1 and both consequence
scopes with a late-adapter bound of 2. Use blended scent radius 2 with a 32-step
field lifetime, movement history off, and episode publication of neural shared
consequences. Keep self-sufficient lineage selection for both species; GEP's
shared case publication remains its separate mechanism.

Preserve the prey PPO update settings: `discount_factor: 0.98`, `gae_lambda: 0.95`,
`rollout_steps: 64`, `epochs: 4`, `batch_size: 16`, `clip_ratio: 0.2`,
`entropy_coefficient: 0.03`, `value_coefficient: 0.5`, `max_grad_norm: 0.5`,
`target_kl: 0.03` and `normalize_advantages: true`. The MLP uses `tanh`.
Its local witnesses use `history_steps: 4` and `max_neighbors: 8`; group sensing
uses `radius: 6` and `max_neighbors: 8`. GEP's direct scene uses
`abundance_scale: 2`; exploration starts at 0.2, floors at 0.03 and decays by
0.999 per decision. These are retained controls, not newly selected values.

The ordered action menus are prey `[move_forward, move_backward, strafe_left,
strafe_right, turn_left, turn_right, rest, eat, reproduce, swim]` and predator
`[move_forward, turn_left, turn_right, rest, attack, reproduce, swim]`. Preserve
that ordering when recreating matching brain/observation contracts.
Day/night is **absent** in this profile; adding it changes the comparison.

**Supported objective:** longer persistence through the tested horizon, more
prey births and less early prey depletion than the preceding fixed-damage GEP
configuration. The evidence is one co-evolving training chain per configuration
on the same seed sequence; it does not isolate frozen-policy improvement or
establish transfer to other maps/learners. See the [feature decision and evidence
limits](biological-feature-decisions.md#optional-juvenile-and-senescent-combat-damage).

**Unresolved objective:** self-sustaining coexistence and reliable prey
replacement. Predator-only worlds at the final frame are not a surviving food
web. Even the minimum 10-point predator hit leaves a full-health prey at 30,
below its breeding threshold, and health recovery is not implemented. Maturity,
mate availability and weak conditional mating choices also limit recruitment.
Do not treat these observations as an adopted healing rule, lower health gate,
wider mating radius or stronger reproduction reward.

For repeatable comparisons, start fresh at seed 100 with
`experiment.world_seed_policy: "increment"`, `retain_brains_between_runs: true`
and `chain_best_brains: true`, retaining this profile's other physics and learner
settings. Episodes within a trained chain share evolving brains/knowledge and
are not independent training replicates. Captured checkpoints resume
their own configuration. Recording only the final ten episodes reduces replay
storage while preserving every episode's summary; it is a storage choice rather
than a survival parameter. Keep capture policy fixed when comparing disk usage.

## Current sensory defaults

New runs from the maintained scenario and algorithm presets use **V7 compact
observations and blended scent, with movement history off (H=0)**, with
general species/action consequence inputs and durable totals by default.
The explicitly selected `coastal_watershed` preset instead uses V8 relationship
observations for its selective food web and mixed habitats.
Explicit opt-outs, richer scopes and publication timing remain authoritative.
This is the requested modeling choice; no birth/survival gain is established. Smell
radius is two dry-cell steps; the field retains the preset's existing lifetime,
or 32 steps where scent is newly enabled. History records personally visible
movement, while scent remains anonymous and does not reveal a target identity.
These sensory defaults do not themselves change top-k, vision radius/angle,
geography or physical eligibility.

The ordinary `seaside` preset explicitly uses predator 210° and prey 150° vision;
fresh defaults and common presets likewise use predator 210° and prey 150°,
resolved by diet. Named 150°/180° comparison presets retain their explicit fields.
This is the requested modeling choice, not a validated superior calibration. The [directional-visibility comparison](experimentation.md#biology-behavior-and-geography)
does not establish a reliable benefit over 150° or 180°.

This is the adopted sensory starting point. Forty presets were promoted to V7;
the minimal `baseline`, archived-brain `champion_lineage` example and explicit
`seaside_150_v5`/`seaside_150_v6` comparison controls retain their base observation
versions; the separate general-consequence default can still add model inputs. This distinction concerns inputs, not visual-angle defaults: baseline
and champion-lineage presets also use predator 210° and prey 150° fields.
`seaside_150_v7` remains the separate late-adapter/auxiliary reference. V1–V6
remain supported for custom configurations and exact saved-state restoration.

The ecological recommendations below retain their existing health, food,
reproduction and reward settings. Their earlier matched evidence predates the sensory and common-lifecycle
promotions; promising V7 observations do not establish better survival
or reproduction across every learner/map. Compare the richer sensory profile on
matched seeds before retuning those physical budgets. In particular, predator
mate-finding and energy balance remain separate calibration concerns; keep
proximal mating radii and mutual consent.

Changing observation/scent/history contracts requires fresh or matching brains.
Exact checkpoint resume keeps its captured old configuration. Local witnessed
observations and auxiliary objectives remain separate opt-ins. Fresh V7 consumers
now use late consequence routing for every learner; explicit input routing remains
available. This is a requested modeling default, not an evaluated fitness gain. See
[preset migration](configuration.md#v7-sensory-preset-defaults).

## Current survival-oriented flat-world profile

For the flat escape/consent setup with trained, compatible species/sex brain
banks, use a lower initial predator density while retaining proximal mating.
The maintained profile is
[`maskable_ppo.json`](../environments/maskable_ppo.json). It already contains the
recommended population, observation and body settings; no density override or
experiment-specific JSON is required. Superseded exploratory configurations
remain local and are not package presets.

| Setting | Current recommendation | Reason or constraint |
| --- | --- | --- |
| Initial populations | 48 prey, 6 predators | Lower starting pressure supports predator feeding and prey replenishment |
| Population caps | 96 prey, 24 predators | Leave room for growth; keep caps separate from starting density |
| Predator mating radius | 3 cells | Preserve physical proximity, visibility and dry-route gates |
| Prey mating radius | 2 cells | Retain proximal pairing |
| Predator kill energy | 60 | Improve feeding support, subject to the existing 120-energy cap |
| Observation top-k | Predator 10, prey 3 | Keep the existing visible-target budgets; V7 requires matching new weights |
| Observation and controller | Version 7, masked PPO; H=0, blended scent and general consequences | Compact current cues; history remains opt-in and physical action masks remain |
| Escape actions | Existing prey backward/sideways actions | Provide learned evasion without automatic escape |
| Child inheritance | Existing scalar crossover | A reliable ecological advantage from whole-parent copying is not established |
| Mutation | Rare child-only mutation, probability 0.0001 | Preserve the existing exploration mechanism without treating it as proven improvement |

To create another scenario, copy this maintained JSON and edit the intended
fields. Keep comparisons explicit rather than reusing a filename whose settings
no longer match the intended control.

Retain the profile's other body, food, reproduction, reward and learning
settings when applying this recommendation. In particular, predator health is
55, initial energy 80, living cost 0.15, movement cost 0.2, attack damage 30 and
attack cost 1. Prey health is 40. Mutual age-scaled consent with a five-step base, maturity,
cooldowns and species/sex brain ownership remain unchanged. The common preset
retains its randomized-world lifecycle. Current presets select self-sufficient
lineage for both diets; explicit lifespan/other criteria remain available. This
curation update is separate from the earlier food/body calibration.

**Supported objective:** reduced starvation and better founder/offspring survival
under the evaluated flat-world policy configuration. **Unresolved objective:**
deeper predator generations. A lower founding population supplies fewer lineage
branches and potential mates; better individual persistence does not establish
better reproductive continuity or long-term coexistence. Do not label this the
best reproductive calibration or extrapolate it to all policies and maps.

## Ordinary PPO adaptation

Current source provides a separately tuned ordinary, unmasked PPO starter in
[`ppo.json`](../environments/ppo.json). Its objective is cold-start feeding,
survival to maturity and proximal reproduction over 1,500-step flat-world
episodes. Do not transfer the masked-PPO outcome claims or weights above to it.

| Setting | Ordinary-PPO recommendation | Purpose |
| --- | --- | --- |
| World and founders | 32×24 cells; 64 prey, 6 predators | Increase encounters while retaining a prey buffer |
| Predator hunting | Damage 40, attack cost 0.25, kill energy 80 (cap 120) | One aligned attack can kill a healthy prey; reduce wasted-attempt costs |
| Predator breeding energy | Minimum 30; cost 10 per parent | Leave reserves after a successful birth |
| Both species' rewards | Failed action −0.01; base offspring +3 | Reduce repeated early mating penalties and strengthen successful-birth feedback |
| Both PPO templates | Entropy coefficient 0.03 | Retain more action exploration |

Prey health stays 40, sight 10 and movement cost 0.1, with backward/sideways
escape actions. Predator health stays 55. Preserve proximal prey/predator mating
radii 2/3, health gates 32/44, maturity centers 300/100, cooldown centers 225/200,
10% timing deviations and five-step base consent with youth-scaled windows and safe movement/turning persistence. Neither proximity nor
sufficient energy guarantees a birth: both animals must choose consent and pass
the physical gates. Reproduction deducts energy, not health directly.

Separate version-7 templates use prey top-k 3 with `[16]` hidden layers and
predator top-k 10 with `[64, 32]`. Both diets now use the standard
[self-sufficient lineage policy](strong-lineage.md). This curation default
is separate from the food/reward calibration and is not a guarantee of population
sustainability. Rare child-only
mutation remains enabled. Other PPO optimizer settings remain unchanged.

Matched-seed checks, including chained episodes from two independent founder
banks, support this starter over the preceding ordinary-PPO settings for the
stated horizon. They do not establish indefinite coexistence, reliable births in
every episode, better descendant policies or optimal settings on unseen seeds.
The smaller world, larger prey buffer and energy budgets change ecological
support as well as learning incentives. Keep these factors explicit in comparisons;
more births or survival alone are not evidence of learning.

The templates now have 104 inputs/ten actions for prey and 155 inputs/seven
actions for predators, including blended scent and general consequence inputs
without movement history. This requested preset choice is not a measured
survival/reproduction improvement. Stock legacy 20-input PPO banks cannot initialize them. Start fresh or
load compatible ordinary-PPO V7 weights. Body/reward settings alone do not
change the sensory signature, but this V7/scent promotion does. Exact checkpoints and recordings keep
their captured configuration, so resuming an older campaign does not apply this
calibration.

The preset makes bounded recovery/best-brain retention explicit. Full-detail
capture selects the final two scheduled training episodes; the global selector
default remains -1. Disable that selection with `--record-last-episodes -1` to
inspect all episodes. See [the current PPO preset](configuration.md#current-ordinary-ppo-preset).

## Optional prey-maturity profile

For warm-start **A2C prey and masked-PPO predators on seaside**, the best supported
of the current single-factor survival controls is to disable unprovoked prey
aggression while retaining food/path challenges:

```json
"competition": {
  "enabled": true,
  "damage": 5.0,
  "energy_cost": 1.0,
  "food": true,
  "blocked_path": true,
  "aggression": false
}
```

Apply this to the resource-eating species only; predator competition is unchanged.
The objective is survival to maturity with breeding reserves, **not** demonstrated
sustainable reproduction. Keep the tested control's other parameters fixed:
prey health 40, strict breeding health >32, minimum energy 30, predator damage
40, proximal mating radii 2/3, reciprocal current sight and mutual consent.
Use eligible mate targets and distance-only progress; alignment stays off.
This is an optional calibration, not a change to maintained presets or evidence
for fresh/random brains, ordinary PPO, other maps or general ecological fitness.

More mature prey did not yield more births or productive descendants, and predator
recruitment was lower. Food/path contests can still injure prey. A damage-25
attack is nonlethal to a full-health prey but leaves 15 HP, below breeding health;
without recovery, less lethal hunting alone need not preserve reproduction.
Do not promote that damage control as a breeding fix or interpret a single
mature offspring as sustained replacement. See the [decision evidence](biological-feature-decisions.md#prey-maturity-and-preserved-health).

## Terrain-specific settings

Terrain changes travel costs, accessible food, encounters and water risk. Keep
its calibration separate from the flat profile. The maintained terrain presets
currently distinguish maintenance costs from opening reserves:

| Preset | Initial energy, prey / predator | Living cost, prey / predator | Movement cost, prey / predator | Predator attack cost |
| --- | --- | --- | --- | --- |
| [River crossing](../environments/river_crossing.json) | 60 / 80 | 0.05 / 0.075 | 0.10 / 0.14 | 0.25 |
| [Highlands](../environments/highlands.json) | 75 / 100 | 0.07 / 0.10 | 0.10 / 0.14 | 0.35 |
| [Enclosed valleys](../environments/enclosed_valleys.json) | 60 / 80 | 0.05 / 0.075 | 0.10 / 0.14 | 0.25 |

These are current preset values, not evidence that the same choice is optimal
after changing geography, policy, placement or observation contracts. Higher
initial energy also increases the energy granted to every newborn. Keep that
subsidy explicit when interpreting survival, rather than crediting it to learning.

## What to measure before changing a recommendation

- **Energy:** food-energy coverage, starving animal-step fraction and starvation
  deaths per animal-step. Initial stores and newborn grants are separate inputs.
- **Predation:** prey survival to each captured randomized maturity deadline,
  predator kill rate and feeding distribution. More efficient hunting can still deplete the prey population.
- **Reproduction:** health strictly above the breeding threshold, sufficient
  energy and dry position at first observed randomized maturity, followed by
  actual age/cooldown eligibility and proximal mate opportunities,
  mutual consent, birth space, offspring that become parents and lineage depth.
- **Persistence:** both species' populations, censoring at the horizon and
  repeated-seed consistency. Raw births alone are insufficient.

Reproduction spends energy, not health directly. Starvation damages health after
energy is exhausted, and there is no health recovery. A brief energy shortage can
therefore permanently remove an animal's breeding eligibility. More health only
extends the margin; it does not supply food or restore already lost health.

## Updating this guide

After a relevant experiment, assess whether it changes the supported calibration.
Replace the current recommendation only when matched evidence supports the
intended objective without an unacceptable regression. Record the affected
settings, applicable terrain/controller/initialization conditions, reason and
remaining uncertainty. If no improvement is established, keep the current choice
and its limitations rather than appending another trial report.

Keep mating radius proximal unless an explicit objective authorizes changing it.
Compare one intervention at a time, retain the control, use held-out seeds for
promotion decisions and distinguish training from frozen-policy evaluation.
Adopted JSON changes must be validated; an experiment by itself is not a release.

## Preset ownership and compatibility

Promote supported settings into the common preset for the evaluated controller
and geography. Do not retain a separate public JSON for every trial variant or
copy a flat-world result into unrelated algorithm/terrain presets without evidence.
Keep superseded controls local; small test fixtures may retain old input/action
contracts solely for regression coverage.

The maintained masked-PPO profile uses version-7 observations with history off
and blended scent, prey k=3 and
predator k=10, with prey escape actions. Old nearest-only/version-1 weight banks
are incompatible with those signatures. Start fresh or load compatible weights;
exact checkpoints and recordings continue using their captured configurations.
The preset starts fresh unless compatible saved brains are requested. Evidence
for this recommendation used trained banks; fresh initialization can produce
different outcomes. The common name is stable, while its supported defaults
can improve.

## Rolling-hill climbing effort

The `rolling_hills` preset uses uphill energy costs **3.0 for prey / 4.0 for
predators per height unit**, with the shared energy-demand reward coefficient
−0.01. This produces additional uphill feedback −0.03 / −0.04 and makes a
height-0-to-3 ascent consume 9 / 12 extra energy. Flat/downhill costs, proximal
mating radii 2/3 and the one-unit climb limit remain unchanged. Health is affected
indirectly through starvation if energy runs out, with no direct climb damage.

These values strengthen terrain effort; their effect on long-term survival and
reproduction has not been established. Keep other ecology settings fixed when
assessing them, and reduce effort if energy coverage or breeding deteriorates.
There is no movement-duration change. See [the map and configuration](geography.md#rolling-hills).


## CUDA execution tuning

For the measured dense DQN/DDQN workload on a single Tesla T4, the current fastest
tested execution choice is FP32 CUDA computation with CPU Adam and automatic CPU
action inference, using a 64-agent batch cap and 32 MiB workspace cap. If retaining
FP64 arithmetic, prefer GPU Adam within the tested workload. These choices tune
runtime cost; they do not establish better survival, reproduction or learning
quality and do not change environment presets or package defaults.

Use the [best tested runtime settings](cuda.md#best-tested-runtime-settings) for
flags and hardware/workload limits, and the
[V3 benchmark evidence](releases/0.0.2.30.md#kaggle-t4-optimizer-comparison) for
timing and host RAM. Do not transfer these optimizer-placement recommendations to
other learners or treat two available GPUs as a measured dual-GPU speedup.

<a id="optional-collective-prediction"></a>

## Collective prediction and optional objectives

Persistent species/action totals preserve general evidence across context-cache
eviction. Fresh runs enable `consequence_learning.persistent_action_totals`
by default; explicit false and captured legacy omission retain older aggregation; contextual capacity still bounds detailed memory.

Private PPO/masked-PPO auxiliary outcome prediction is an experimental objective,
not an adopted survival or reproduction calibration. The `0.1` coefficient in
`land_bridge_collective` is a starting value for controlled comparisons, not a
best-performing recommendation. Keep the observation-only preset as a baseline;
limited matched checks do not establish a reliable held-out improvement. Do not
combine changes to health, rewards, mating radius or populations when attributing
an effect to this objective. See [semantics and comparison workflow](social-learning.md#auxiliary-outcome-prediction-for-private-ppo-brains).

## Common lifecycle defaults and calibration scope

Fresh experiments now resolve [species-owned aging and youth drive](lifecycle.md),
with safe movement/turning preserving consent. Each species may set different
onsets, decay increments, youth windows and intent durations. Reward coefficients
above are base coefficients: successful-birth reward is youth/health-scaled.
These common mechanics are not evidence of a newly optimal ecological calibration.
Re-evaluate population replacement and offspring survival on matched seeds before
extending earlier sustainability claims; exact legacy resumes retain old rules.

## Champion qualification under aging

Use the standard [self-sufficient lineage policy](strong-lineage.md) for both
diets when population replacement and productive descendants are the objective.
It is now the maintained preset default; explicit lifespan/legacy lineage remain
comparison choices. Keep physical mating radii proximal; curation
changes do not require widening radius or removing mutual consent.

The current support is finite-horizon, ordinary-PPO training with V7 inputs,
blended scent and gradual aging. Matched-seed checks support stronger prey
replacement and more independently feeding descendants relative to original
lineage. Predator persistence remains limited: selecting productive families does
not by itself solve hunting-energy deficits. This is a selection recommendation
for that objective and setting, not a claim of stable populations or improved
frozen-policy performance on unseen worlds. Keep other criteria and original
lineage explicit in comparative configurations.

Judge offspring feeding/hunting evidence, births per animal-time, extinctions and
energy coverage together. Maturity alone can be funded by newborn energy; highest
generation alone is therefore insufficient evidence for a better champion.

Fresh presets also enable [challenge](competition.md). This adds a learned
action, damage and effort to the ecology; previous survival/reproduction support
is not a calibration guarantee with contests enabled. Use explicit per-species
`competition.enabled: false` controls when isolating the earlier physical setup.

## Ready-mate learning controls

Fresh mate targeting now favors visible ready conspecifics, with a bounded
0.5 lifetime approach-reward budget. These are new motivation controls, not a
validated replacement for the food/health calibration above. Keep the existing
proximal radii and mutual consent; compare offspring self-sufficiency and
population replacement before claiming better sustainability. Use explicit
nearest/zero settings as controls. See [the exact mechanism](lifecycle.md#learning-to-seek-a-ready-mate).


The unadopted pursuit/per-cycle feedback bundle has been removed. Keep lifetime
mate-progress credit; do not add the retired configuration keys. Auxiliary heads
and late consequence adapters remain available. See the
[decision record](biological-feature-decisions.md) for the tested scope.
