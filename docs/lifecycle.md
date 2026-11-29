# Life cycle, youth drive and mating intent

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
meet the unchanged radius, visibility, dry-route, birth-space and capacity gates.
A waiting parent can therefore reproduce while the other turns or approaches,
but no birth occurs at a distance. Existing failed-mating reasons remain valid.

The existing consent input keeps its original scale: remaining time divided by
the base intent window, clamped to [0,1]. Longer youth windows saturate at one
until their remaining time falls below the base window. No new per-frame fields are needed:
`mating_intent_until_tick` already records the actual expiry. Inspector/playback
read that stored state; there is no viewer-side decision simulation.

## New runs, old brains and exact resume

`load_config`/`wtf.config.load`, `Experiment` and fresh `NativeExperiment` resolve
and capture these defaults on a private configuration copy. Maintained JSON
presets also contain them explicitly. Custom species retain their explicit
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
there is no juvenile body-growth model or shared policy.

`wtf-analyze` reports the captured youth/persistence settings and mean drive over
observed animal-time. Reward reconstruction uses each parent's recorded age and
health at birth. Sparse recordings retain their normal coverage limits. See
[feature checks](analysis.md#pipeline-feature-checks).
