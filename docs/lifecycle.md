# Life cycle, youth drive and mating intent

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

Aquatic and flying species use [habitat-suitable mating routes and child cells](food-web.md#land-aquatic-and-flying-movement).
Dry-ground restrictions below describe land bodies. Radius, same-species pairing,
mutual sight and consent remain requirements for every habitat.

[Species](species.md) · [Mating gates and failures](mating-intent.md) · [Aging physics](physics.md#optional-aging-and-life-cycle) · [Configuration fields](configuration-reference.md)

New experiments use three common lifecycle mechanisms: per-species senescence,
youth-scaled reproductive motivation, and consent that persists through safe
movement and turning. These are standard fresh-run defaults, not an extra mode
to enable. Every species has its own constants. Predator radius remains 3 in
maintained presets; mutual consent and physical eligibility remain mandatory.

![Age-scaled drive and explicit consent flow](assets/physics/youth-drive.svg)

## Per-species configuration

The `aging` block belongs directly under `species.NAME`. It controls when health
decay starts and how slowly its rate increases. There is no maximum-age cutoff:

```json
"aging": {
  "enabled": true,
  "onset_age_steps": 650,
  "onset_deviation_pct": 20,
  "health_decay_increment": 0.0002
}
```

Fresh defaults use onset 650 for resource eaters and 900 for hunters, with 20%
variation and increment 0.0002 for both. These are starting settings, not a
validated biological calibration. Set different onset/variation/increment values
for each named species; the implementation uses diet only to select defaults.
Short experiments may end before senescence starts. Explicit `enabled: false`
remains available for controlled comparisons and legacy configurations.

The following fields belong inside each species' existing `reproduction` block;
its maturity, energy, health, cooldown and population settings still apply:

```json
"intent_steps": 5,
"intent_persistence": "safe_movement",
"youth_drive": {
  "rise_steps": 50,
  "peak_steps": 200,
  "fall_steps": 400,
  "birth_reward_multiplier": 2.0,
  "intent_steps": 15
}
```

Partial `youth_drive` overrides are filled from these defaults in new experiments.
The base intent duration and youth peak duration are species-owned: two prey
species and a hunter may all use different values. A larger youth duration
extends an eligible animal's explicit choice, without creating consent.

## Optional age-scaled hunting and contest damage

The current checkout can scale combat damage from juvenile growth through
senescence. This is an **optional extension** of the common health-aging rules,
not enabled by existing presets and not in published package 0.1.0.16. It changes
outgoing hunting damage and competition damage, not body size, maximum stats,
movement costs or the brain's architecture.

![Independent combat maturity and senescence factors scale outgoing damage while preserving private policies and existing combat resolution](assets/physics/age-combat.svg)

Add `combat` inside the species' existing enabled `aging` block:

```json
"aging": {
  "enabled": true,
  "onset_age_steps": 650,
  "onset_deviation_pct": 20,
  "health_decay_increment": 0.0002,
  "combat": {
    "maturity_age_steps": 200,
    "birth_damage_multiplier": 0.25,
    "senescent_decline_per_step": 0.001,
    "minimum_damage_multiplier": 0.25
  }
}
```

Each species supplies its own constants. Combat `maturity_age_steps` is
**required and independent of reproductive maturity**; the implementation never
infers it from reproduction settings. It is an integer in `1..10000000`. The birth
and minimum multipliers are numbers in `[0.000001,1]`, defaulting to 0.25.
Senescent decline is in `[0,1]`, defaulting to 0.001 per simulation step. Zero
senescent decline disables only the late-life damage reduction; juvenile growth
still applies. `aging.enabled` must be true whenever `combat` is present.
Omitting `combat` keeps the earlier fixed base damage exactly, even when ordinary
health aging is enabled. There is no fresh default injection for this sub-block.

### Damage calculation and timing

Let `a` be age at the **start of the action**, before this step's metabolism
increments age. Let `S` be the animal's existing private randomized senescence
onset, `M` its explicitly configured combat maturity, `b` the birth multiplier,
`r` the senescent decline rate and `f` the minimum multiplier:

```text
growth = b + (1 - b) × min(1, max(0, a) / M)
old    = max(f, 1 - r × max(0, a - S))
factor = growth × old
outgoing damage = configured base damage × factor
```

The newborn starts at `b`. With maturity before senescence, juvenile damage rises
linearly to full base damage, stays there during prime age, then gradually
falls after `S`. Combat decline starts after the onset (`a > S`); passive health
aging still follows its own existing post-metabolism `age - S + 1` rule. Both use
the same deterministic private onset, with no extra RNG draw or saved schedule.

These are illustrative calculations for `M=200`, one private onset `S=650`,
`b=f=0.25` and `r=0.001`, not observations or a claim that an animal survives to
those ages:

| Action-start age | Damage factor | Base hunting damage 8 | Base contest damage 5 |
| ---: | ---: | ---: | ---: |
| 0 | 0.25 | 2 | 1.25 |
| 100 | 0.625 | 5 | 3.125 |
| 200 through 650 | 1 | 8 | 5 |
| 900 | 0.75 | 6 | 3.75 |
| 1400 and later | 0.25 | 2 | 1.25 |

Maturity and senescence may overlap if configured that way: the factors multiply,
so full prime damage is not guaranteed. **The minimum is a floor on `old`, not
on the combined factor.** For example, with `M=2000`, `S=650` and the same other
constants, age 1400 gives growth 0.775 and old 0.25, hence factor 0.19375.

### What changes in combat, learning and playback

- Hunting scales each attacker's own base damage before simultaneous harm is
  summed. Actual harm is still capped by remaining target health and attributed
  proportionally to each scaled contribution; overkill cannot multiply damage
  rewards.
- Both challenge and preference competition apply the **winner's** species/age
  factor to contest damage, capped by the loser's remaining health. Winner
  selection remains current health/max-health plus energy/max-energy after
  existing effort; no age factor is applied to that strength formula.
- Normal attack/contest effort, physical eligibility, masks, mating and all
  configured reward coefficients remain unchanged. Damage-based feedback uses
  actual reduced harm. Existing health aging can separately affect strength and
  survival through the animal's current health.
- Existing policy inputs, including the reproductive `Maturity` cue, retain
  their meanings. No combat-age scalar, hidden onset or new instinct is sent to
  the brain. Every neural/GEP controller remains independent and receives the
  ordinary resulting outcomes.
- Configured body attack/contest damage remains the **base** value. Existing
  damage events show actual inflicted harm; there is no new per-frame body
  multiplier, replay stream or checkpoint ledger.

The selected animal's basic inspector attributes can derive **Combat power**,
**Attack damage** and **Contest damage** from captured configuration, recorded
age and exact run seed. These describe potential next-action output, not a
successful hit, guaranteed contest win or reconstruction of the preceding attack.
Rows are omitted for absent/disabled combat or missing/imprecise seeds; the viewer
accepts safe integer seeds or exact decimal strings, including large unsigned
seeds through 64-bit integer reconstruction. It does not guess from an already
rounded JavaScript number. No extra stored multiplier or request is needed.
See [inspector interpretation](viewer-visual-reference.md#age-scaled-combat-attributes).

Model signatures/weight shapes do not change, so compatible saved brains can be
used in a fresh configured world. That changes its physics; it does not reproduce
an old run. Exact old checkpoint absence preserves fixed combat damage. Rebuild
the optional native engine for capability **20** and restart existing processes.
Correctness/parity tests alone do not establish survival or reproduction benefits.
The [seaside PPO/GEP survival profile](calibration.md#seaside-ppo-preygep-predator-survival-profile)
now recommends explicit values for that local setup after scoped evaluation.
Bundled presets and universal defaults remain unchanged.

## How youth motivation works

Let `t = age - reproduction.min_age_steps`, using the **central** maturity age.
The envelope is zero for `t <= 0`, rises linearly to one over `rise_steps`, stays
at one for `peak_steps`, then falls linearly to zero over `fall_steps`. Current
health further scales it:

```text
drive = age_envelope × clamp(health / max_health, 0, 1)
parent reward = per_offspring × [1 + (birth_reward_multiplier − 1) × drive]
chosen intent = round_half_up(base + (max(base, youth_intent) − base) × drive)
```

Each successful parent receives its own age/health-scaled reward. With base
reward 3 and multiplier 2, a full-health parent at peak drive receives 6; a parent
outside the youth window still receives 3. Energy-cost feedback is unchanged.
Failed attempts receive no birth bonus. A multiplier of 1 preserves the existing
birth reward, and a youth intent at or below the base adds no duration.

The actual randomized maturity gate is checked separately. Youth drive never
makes an immature animal eligible, bypasses cooldown, replenishes health/energy,
or forces a reproductive action. It does not use the hidden future aging onset,
so two animals can share an age envelope but have different senescence schedules.

**Brain shapes are preserved.** Drive schedules rewards and intent duration;
it is not appended to the observation vector or applied as a forced action/logit
bias. Existing health, readiness and local consent inputs retain their roles.
All built-in algorithms receive the resulting ordinary transition rewards;
PPO remains on-policy. This scheduling does not itself teach mate approach or
guarantee better reproduction; evaluate mature offspring and later generations.

## Persistent consent and safety

An eligible `reproduce` choice grants the age-scaled duration, including that
step. Choosing it again can refresh intent. Rest, turning and successful dry
walking preserve the existing deadline; they never renew it. Backward and
sideways walking follow the same rule when those actions are configured.

Blocked walking, swimming, feeding, attacking and challenging clear intent.
Turning/walking also lose consent after acute damage, forced river movement or
contest displacement.
Ordinary age-related health loss is not an acute interruption; the existing
health threshold can still make the parent ineligible. Rest retains its existing
behavior, subject to the normal personal eligibility gates. Low energy, low
health, water, cooldown and death can clear consent regardless of the chosen
movement. A successful pair consumes both parents' intents.

Both parents must independently consent, remain same-species/opposite-sex and
meet the radius, mutual-sight, dry-route, birth-space and capacity gates.
A waiting parent can therefore reproduce while the other turns or approaches,
but no birth occurs at a distance. Existing failed-mating reasons remain valid.

The existing consent input keeps its original scale: remaining time divided by
the base intent window, clamped to [0,1]. Longer youth windows saturate at one
until their remaining time falls below the base window. No new per-frame fields are needed:
`mating_intent_until_tick` already records the actual expiry. Inspector/playback
read that stored state; there is no viewer-side decision simulation.

## Mutual visual access

Fresh runs resolve `species.<name>.reproduction.require_mutual_visibility: true`.
Each potential parent must see the other from its current body and heading,
using its own effective vision radius, directional field, water sight credit
and ordered wall ray. Night-time range changes therefore apply to each parent
separately. Proximity and unobstructed line of sight alone are insufficient.

The same reciprocal check filters dedicated mate/readiness/intent cues and
existing approach feedback, the physical `reproduce` opportunity mask and final
birth resolution. It is independent of general target top-k slots: a mate does
not have to occupy a food/prey/predator slot. General target sensors remain
one-way visual sensors. Ordinary PPO remains unmasked; invalid attempts can
still fail with `mate_not_visible` when candidates are reachable but mutual sight
is missing. Radius, dry-route, readiness, active consent, space and capacity
remain separate requirements. Consent never turns a hidden animal into a mate.

Explicit `false` and captured legacy omission retain the prior wall-LOS birth
and mask gate and one-way visual mate cues. Exact restore/native import never
inject the fresh default. This changes no input width, model signature or
artifact format; compatible old weights in a fresh run follow its new world
rules. Rebuild native execution for lifecycle capability 17.

## New runs, old brains and exact resume

`load_config`/`wtf.config.load`, `Experiment` and fresh `NativeExperiment` resolve
and capture these defaults on a private configuration copy. Maintained JSON
presets contain explicit lifecycle values; mutual visibility may resolve at fresh
load rather than being written in each preset. Custom species retain their explicit
values; defaults never copy one species' mutable settings into another.

Exact checkpoint restore and native import of an existing experiment preserve
its captured rules. A legacy checkpoint missing aging, youth drive or persistence
continues without newly injecting those mechanisms; historical rest-only consent
and rewards remain supported. Passing an old environment JSON to a **new** run
adopts the new defaults. The low-level `World` executes the supplied configuration
verbatim, which is needed for legacy restoration and controlled physical tests.

No network input/output dimensions, signatures, parameter layouts or brain weight formats
change. Existing compatible species/sex saved brains can seed fresh runs; their
world and reward schedules follow the new run's configuration. Exact resume
preserves both policy/training state and old world rules. Newborns keep age zero,
full species health and independent inherited brains with rare child mutation;
there is no juvenile body-size/stat-growth model or shared policy. The optional
combat block changes outgoing damage growth only; reproductive maturity remains
a separate setting.

`wtf-analyze` reports the captured youth/persistence settings and mean drive over
observed animal-time. Reward reconstruction uses each parent's recorded age and
health at birth. Sparse recordings retain their normal coverage limits. See
[feature checks](analysis.md#pipeline-feature-checks).

## Learning to seek a ready mate

Fresh runs use these species-owned reproduction settings:

```json
"mate_observation": "eligible",
"mate_progress_reward": 0.5,
"mate_progress_mode": "distance"
```

![Ready-mate sensing, bounded approach feedback and offspring-success selection](assets/physics/mate-seeking.svg)

`eligible` selects the nearest **mutually visible, personally ready, opposite-sex animal
of exactly the same species** for the existing mate position, readiness and
visible-intent slots. A nearer immature, unhealthy, hungry or cooling-down animal
does not hide a farther ready mate. Selection uses current sight range, heading,
field of view, line of sight and ID tie-breaking. It never reveals a hidden mate.
Optional `mate_observation: "consenting"` selects among personally ready visible
mates by **observed active intent first, then distance, then ID**. With no active
intent it falls back to the nearest ready mate. It uses the existing visible
intent cue, not a partner's pending action or future choice, and creates no
consent. `eligible` remains the fresh default; `nearest` and all existing visual
and mutual-sight controls retain their behavior. Approach targets remain
personally ready; `consenting` applies the same intent priority to those targets.

These are prospective targets: personal readiness does not establish a clear
route, free birth cell, mutual consent or an available population slot. The
existing local pair-opportunity inputs still test those physical gates.

The observer can see a ready target before becoming ready itself; **approach
rewards** additionally require both animals ready at the start and end of the
step, and available species population capacity at the start. With the fresh
mutual-sight rule, both must see each other before and after the action.

The default `mate_progress_mode: "distance"` preserves existing successful dry
walking credit. Resting, turning, blocked movement, swimming and a partner
walking closer to a stationary actor earn no distance-mode credit. Optional
`"aligned"` instead measures distance plus heading error and can also reward a
voluntary dry `turn_left`/`turn_right` while staying in the same cell. Walking
must produce the actor's own successful movement; a turn must change its own
heading without displacement. In aligned mode, any forced actor movement during
the step—displacement, contest movement or river drift—interrupts credit, even
if a successful walk happened first. Such an interrupted aligned step adds no
credit or ledger progress. This extra guard leaves legacy distance mode unchanged.
Both modes reject wet endpoints and do not credit
progress caused only by the partner's movement. The previous best cost below is
the minimum of its saved best and the current target's pre-action cost; switching
targets starts that baseline again while retaining spent lifetime credit.

```text
C = distance                                      (distance mode)
C = distance + (1 - cos(heading error))            (aligned mode; C=0 at distance 0)
progress = max(0, min(previous best cost - new cost,
                     cost(old actor position/heading, current mate) - new cost))
credit = min(progress / max(1, current vision radius), remaining lifetime credit)
reward = credit * mate_progress_reward
```

The aligned heading term ranges from zero to two cell-equivalents. A new minimum
cost is required: retreating or turning away and returning to the same cost
earns no additional credit. Lifetime credit starts at one and is shared across
all target IDs. Changing mates can reset the best-cost baseline but cannot
replenish this budget; neither consent cycles nor repeated turns renew it. With
`mate_progress_reward: 0.5`, total approach reward is at most **0.5 per animal
lifetime**. Successful birth retains its separate youth-scaled reward.

This is bounded shaping, not policy-invariant potential shaping or evidence of
better reproduction. It forces no action, creates no consent, widens no mating
radius and shares no neural policy. The new modes are opt-in; common presets and
fresh defaults remain eligible targeting with distance-only progress.

The private recovery ledger retains the same three scalars per living animal:
target ID, best cost (distance in the original mode) and spent credit. Death
removes it; children begin independently. It survives exact recovery and GRPO
trial copies, resets in a new episode and is absent from per-animal replay
frames. Nonzero reward uses the existing `mate_progress` event; voluntary aligned
turns report `ready_alignment`, while walks retain `ready_approach`. No extra
input, target history, shared model state or checkpoint field is added. Captured
mode omission retains distance semantics exactly.

### Selection for successful offspring

Fresh unspecified selection and maintained presets use `lineage` with
`lineage_qualification: "self_sufficient"` for **both diets**. A successful birth
alone is insufficient: a child must survive the evidence window, gain its own
food/hunting energy and satisfy the configured health/energy coverage gates.
Only then is either parent credited with a productive child. See
[self-sufficient lineage](strong-lineage.md) for thresholds, ranking, deceased
parent limitations and provisional fallbacks. This is champion selection;
it does not add a delayed child-outcome reward to the parent's PPO rollout.
All prior selection criteria and explicit CLI overrides remain available.

### Compatibility and controls

Existing V1–V7 brains retain their signatures and dimensions. Mate observations
exist in V3–V8; V1/V2 have no mate slots, though the common physical/reward rules
still work. Current V7 diagrams render the same position and intent fields;
the selected target follows the captured `mate_observation` setting.

To retain prior behavior explicitly, choose `"mate_observation": "nearest"`
and `"mate_progress_reward": 0`. Exact old checkpoint restore/import keeps
captured settings; omitted legacy fields mean nearest-any-readiness targets
and zero approach feedback. Fresh loaders fill missing fields with the new
settings, so use explicit controls for an old JSON used to start a new experiment.
Old brain weights load without padding or reshaping, but the new targeting
semantics, reward and selection can change subsequent learning. Physical birth
still requires the configured radius (**3 for maintained predators**) and
mutual explicit mating intent.

### Efficient progress preparation

Approach feedback builds mating-only phase data and reuses static ray caches;
it does not rebuild food, scent, visual-history or social observations. Dynamic
readiness and candidate buckets are rebuilt before/after movement. Normal
observations still update once after the physical step. Native progress phases
omit full observation grid/food/model-layout scratch. Saved values, credit-ledger
recovery, action order and replay contents are unchanged. See
[the bounded scope and measured costs](performance.md#mating-only-approach-reward-preparation).


For native execution after updating sources, rebuild with
`python -m work.build_native_engine`. The Python wrapper rejects an older native
binary when these new reward modes are requested, including file restore and
explicit imports. Older binaries remain usable for their supported legacy rules.
Exact continuation of an enabled-feedback checkpoint requires updated execution
code; replay formats and compatible brain weight shapes remain unchanged.
