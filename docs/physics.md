# Physics and simulation rules, illustrated

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Project overview](../README.md) · [Geography and configuration](geography.md) · [Rewards](rewards.md)

This guide explains what physically happens during a simulation step, separately
from what an animal observes, which action its policy selects, and the reward
used for learning. The world is a discrete grid with authored movement, energy,
combat and reproduction rules—not a continuous rigid-body physics engine.
One step advances simulation time; viewer playback speed does not change it.

## Rules at a glance

| Mechanism | Simulation rule | Configure or inspect |
| --- | --- | --- |
| Movement and collisions | One-cell voluntary moves; occupied starting cells block entry, swaps and following; competing empty-cell claims use seeded resolution | Species actions/body; [escape actions](escape-and-consent.md#movement-decisions) |
| Rivers | Land bodies use swim entry/exit; aquatic bodies move normally in water; flyers ignore currents and water harm | Terrain/map and species locomotion; [geography](geography.md) |
| Elevation | Land-body climb limits gate motion and uphill effort; aquatic/flying bodies skip terrestrial climb charges | Species locomotion and elevation map |
| Sight | Range, heading-relative field of view, wall occlusion and optional directional water credit; elevation does not occlude sight | Body vision, water bonus and [observation slots](observations.md) |
| Food and health | Configured resource/animal food gains replenish energy; starvation, attacks, drowning, stranding and per-species aging damage health | Resources, body and [cost/reward accounting](rewards.md) |
| Reproduction | Mutual consent and fresh mutual sight plus proximal physical eligibility; both parents pay energy | [Consent windows and failure reasons](mating-intent.md) |
| Day and night | Optional sunlight changes species-specific sight and energy costs | [Day–night configuration](day-night.md) |

Parameters belong to each environment and species. Numerical examples below
illustrate the supplied controlled scenarios; they are not universal defaults
or a claim that every maintained preset still uses those exact values.

For configured food edges, omnivory, water resources and land/aquatic/flying
movement, use [food-web and habitat physics](food-web.md). The worked swim and
climb illustrations below depict land bodies unless stated otherwise. They do
not impose swim/drowning rules on fish or flyers.

## What happens in one step

The experiment gathers one action from each living animal before advancing the
world. Physical resolution then proceeds in this order:

1. **Turn and move.** Resolve voluntary movement, terrain eligibility, destination
   contention and successful swimming/uphill charges.
2. **Apply currents.** Accumulate fractional flow and resolve permitted drift.
   Subsequent interactions use the resulting positions.
3. **Configured competition.** The default mode resolves explicit same-species
   challenges, including damage and valid retreat/advance. Optional
   [preference mode](competition.md#optional-preference-based-contests) also
   resolves same-species representatives during destination contention in step 1;
   after drift, it handles still-blocked residents and scarce-food priority. Both
   order food winners before ordinary eaters. Passive yielding is movement, not a
   fight. Fresh runs retain challenge mode and old checkpoints retain captured rules.
4. **Feed and attack.** Resource-permitted animals feed; attacks against their
   configured edible species are collected and resolved
   together. Kill energy goes to one seeded credited attacker. An animal can
   finish feeding in the step it is killed.
5. **Charge demand and harm.** Spend ordinary living/action energy, advance age,
   charge applicable water maintenance or progressive aquatic stranding, and apply
   drowning/starvation damage where eligible.
   Configured senescence applies afterward to living animals, before births.
   Fresh runs enable per-species aging; explicit opt-outs and old captured rules remain supported.
6. **Remove deaths and resolve births.** Only surviving eligible pairs can
   reproduce. Consent, distance, route, capacity and free child space are checked
   at this phase, after movement, combat and energy spending.
7. **Finish the transition.** Account for rewards/failures, regrow resources up to
   their caps, advance world time and prepare the next observations. The experiment
   updates parent controllers before creating independent inherited child brains.
   A newborn does not receive an experience update on its birth step.

This ordering matters: an available decision is not a guaranteed outcome after
other animals act. The viewer renders saved outcomes; its animations do not
apply another movement, attack or energy charge.

## Interactive and visual examples

The [interactive physics explorer](assets/physics/explorer.html) contains all four
views—visibility, swimming/current, elevation and reproduction—with both prey
and predator settings. On the Zensical website, follow the link to open the interactive page directly.
When browsing the repository on GitHub, HTML is shown as source; download/open
the file locally instead. The SVG figures below render in both places.
The explorer needs no ChatGPT session, Python backend or network libraries.
It preserves a simplified older fixture: circular 360° sight, V2 inputs, no aging,
radius-2 same-step mating and fixed example rewards. These are demonstration
controls, not current fresh-run defaults; use the [lifecycle guide](lifecycle.md)
and [current input layouts](observations.md) for those contracts.

If you prefer a local URL, from the repository root:

```sh
.venv/bin/python -m http.server 8002 --directory docs/assets/physics
```

Then open [the explorer](http://127.0.0.1:8002/explorer.html). Stop that temporary
server with Ctrl-C. It is separate from the simulation viewer on port 8000.

For animated vector examples using the current board renderer, see the
[terrain gallery](geography.md#recorded-terrain-previews). The diagrams below
are controlled physics illustrations, not screen recordings.

For the training, archive, storage and cache diagrams, see the
[documentation visual guide](visual-guide.md).

## Actual valley layout

![Actual valley founder positions, three-cell gates and food allocation](assets/physics/valley-layout.svg)

This controlled layout snapshot uses world seed 100: 48 prey inside,
12 predators outside, two three-cell gates, and food split into 30 inner-boundary,
30 outer-boundary and 20 farther-away patches. These are starting zones, not
permanent movement restrictions. The river is outside the left wall.

## Sight before and after water credit

![Normal sight compared with water-extended sight across a three-cell river](assets/physics/visibility-water.svg)

Prey have normal radius 6. Three intervening water cells grant three extra cells,
so a target nine cells away becomes visible. Only rays crossing water receive
credit; enabling the bonus does not increase the range equally in every direction.

![Dry direction limits, wall occlusion and visible elevated terrain](assets/physics/visibility-limits.svg)

Dry rays retain the base radius. Walls block line of sight even across water.
Elevation currently changes movement cost but does **not** occlude sight; other
animals also do not occlude it. These illustrated cases use a 360° field. Current species can instead configure
150°/180° forward fields or 210° fields extending 15° behind each side; turning
then changes visible targets. Range is
Euclidean distance; occlusion and water credit follow integer Bresenham rays.

![Prey and predator visibility at the same target distance](assets/physics/visibility-species.svg)

Prey use radius 6, up to 9 across water; predators use radius 8, up to 11. The
bonus is capped at 3 and counts only water strictly between observer and target.
Water at the observer or target alone adds no credit.

![The actual valley's left gate and one-cell river before and after sight credit](assets/physics/visibility-valley.svg)

This crop uses the actual valley geometry with example animal positions. Its
river is one cell wide, so it grants **one** extra cell along this ray, not an
automatic three. The three-cell river in the earlier figures is a controlled
example used to show the maximum extension.

The brain does not receive this whole shaded visibility grid. It receives up to
`observation_top_k` visible target vectors for each of food, resource-eating animals
and prey-eating animals, ordered by proximity, plus body, heading, blocked-neighbor
and version-specific inputs. At the default top-k of 1, terrain observation
version 2 has 32 values; each additional target slot adds 12. Other observation
versions have their own input layouts; see [animal observations](observations.md).
With the water bonus enabled on a wet map, target vectors are normalized by the
maximum possible radius. See [the detailed rule](geography.md#directional-sight-across-water).

Fresh vision defaults by diet to ±75° (150° total) for resource eaters and ±105°
(210° total) for prey eaters. Explicit 150°/180°/210°/360° configurations and
captured old circular worlds remain supported; see
[forward fields](observations.md#forward-visual-field).

## Walking, swimming and currents

Walking moves one cell relative to heading. Optional `move_backward`,
`strafe_left` and `strafe_right` preserve heading and use the same collision,
slope and walking-effort rules as `move_forward`. They are learned choices,
not automatic escape. Movement resolves before attacks, so a successful escape
can leave an attack cell. Successful safe dry walking preserves chosen mating
intent in fresh runs; blocked walking cancels it. [Escape and visible consent](escape-and-consent.md) explains the
input/action compatibility boundary.

![Relative walking directions and local consent observations](assets/diagrams/escape-and-consent.svg)


![Walking into water fails, swimming succeeds, and weak swimmers cannot enter](assets/physics/swimming.svg)

These panels use predator settings. Walking cannot enter or leave water; animals
must choose `swim`. At depth 1, a predator needs at least 25 HP and energy strictly
greater than the stroke plus uphill cost. Low-health animals cannot enter by
swimming. Blocked attempts still pay normal living/movement-attempt costs and
receive the configured failed-action reward penalty.

![Fractional currents move an animal after swimming and stop at dry land](assets/physics/currents.svg)

Current displacement is separate from the chosen action. The example current is
(+0.4, +0.75) cells per step. Fractional components accumulate until whole-cell
movement is possible. Intermediate cells, walls, occupied cells, climb limits
and blocked diagonal corners constrain drift. Dry landing clears the remainder.
Normal movement also forbids swaps and following into a cell vacated in the same
phase; competing claims use seeded random resolution.

![A weak animal resting in water loses health and dies from drowning](assets/physics/drowning.svg)

Resting in water still incurs living and water-maintenance costs, and the current
still moves the animal. Weak, exhausted or nonswimming animals take drowning
damage. Here a predator starts at 10 HP and loses 2 HP per step at depth 1.
The explorer also includes healthy/weak variants of each water action and every
intermediate step, rather than just the selected frames shown here.

## Height and energy

![An allowed one-unit climb, a blocked two-unit cliff and a downhill move](assets/physics/elevation.svg)

A predator pays 1.3 additional energy per height unit gained. A +1 climb therefore
costs 1.515 total energy here: 1.3 uphill + 0.14 movement + 0.075 living. A +2 cliff
exceeds `max_climb: 1` and blocks movement; ordinary attempt costs still apply.
Downhill has no extra cost or refund. Prey use their own configured coefficients.

## Food, attacks, starvation and death

With aging disabled, there is no passive HP decay; health does not recover.
Living/actions spend energy; starvation, attacks, drowning and per-species aging
deal damage. Food restores energy rather than repairing HP. Resource consumption is bounded
by available food and remaining energy capacity; resource growth is capped by
configuration. Attacks reach the cell ahead; resource eating checks the current
cell and then the cell ahead. Attack damage is capped at remaining target health,
and credited kill energy is capped by the attacker's energy capacity. Dead
animals are removed; their bodies do not remain as edible resources.

Blocked walking/swimming and failed attacks still incur their applicable normal
attempt costs. A failed swim does not pay the successful stroke/climb surcharge.
Physical energy spending and the scalar learning reward are separate: the
reward coefficient does not spend the body's energy a second time. See
[reward accounting](rewards.md#physical-costs-and-learning-feedback) for the
complete contract.

<a id="optional-aging-and-life-cycle"></a>

## Per-species aging and life cycle

![Health is stable before a private randomized onset, then progressively declines; births start a new independent life](assets/physics/aging.svg)

Fresh experiments use per-species `aging` by default. It is independent of the learner and works in both
Python and C++ execution, with all built-in algorithms. Legacy captured checkpoints
without this block retain their previous physics; fresh runs resolve explicit
defaults. See [lifecycle configuration](lifecycle.md) for youth drive and intent. This is a simple senescence
model, not a calibrated biological lifespan model or a body-size growth stage.
An optional [age-scaled combat extension](lifecycle.md#optional-age-scaled-hunting-and-contest-damage)
adds juvenile damage growth and late-life damage decline using an explicitly
separate combat maturity; existing presets keep fixed outgoing damage.

```json
"aging": {
  "enabled": true,
  "onset_age_steps": 650,
  "onset_deviation_pct": 20,
  "health_decay_increment": 0.0002
}
```

Place the block inside the relevant `species.NAME` object. Onset is drawn once
conceptually for each animal: with these settings it falls inclusively between
ages 520 and 780. It is derived deterministically from world seed and animal ID;
newborns get their own schedule. It consumes no action, placement, reproduction
or learning RNG draws. Same-seed worlds reproduce the same schedules. Only a
bounded cache of living animals' onsets is kept; seed, ID and configuration
reconstruct it on checkpoint restore and in isolated GRPO trials. No extra
per-frame body fields or brain inputs are stored.

At age `S`, the first decline step removes `0.0002` HP; the next removes `0.0004`,
then `0.0006`, and so on. At senescent step `n = age - S + 1`, damage is
`min(current_health, health_decay_increment * n)`. Without other injuries,
cumulative damage is `increment * n * (n + 1) / 2`. There is **no configured
maximum age and no terminal-age death rule**: death happens when these health
losses exhaust the animal's remaining health. A healthy 40-HP animal with this
increment runs out after 632 senescent steps; prior injuries can shorten that.
Age is measured in simulation steps, not wall-clock days.

Aging starts after ordinary physical damage and before mating. A lethal attack,
contest, drowning or starvation keeps its existing cause; an animal killed by
senescence records `damage_taken` and `died` with cause `aging`. Existing health
and death reward coefficients apply. Food replenishes energy, not health, so a
well-fed animal can still age and die. Declining health can also make a parent
ineligible under its existing reproduction health threshold. Radius and mutual
consent are unchanged. Children still start at age zero with the existing
species initial health; parents' accumulated age/health loss is not inherited.

The ordinary-PPO lifecycle example keeps all five episode playbacks:

```sh
.venv/bin/python -m wtf run life_cycle --runs 5 --seed 100 --progress
# After building the optional native engine:
.venv/bin/python -m wtf run life_cycle --engine cpp --runs 5 --seed 100 --progress
```

This preset enables onset 650 ±20% for resource eaters and 900 ±20% for hunters,
with increment `0.0002` for both. These are demonstration settings, not evidence
of a calibrated sustainable population. Reproduction remains a learned decision.
Summary death counters, lifespan records and the optional CSV `aging` column
retain the cause. The viewer reuses the natural-death animation and exposes
**Deaths from aging / step** per species in Metrics. Old recordings continue to
work; sparse recordings retain their existing missing-step limitations.

See [species customization](species.md) and the
[complete field reference](configuration-reference.md) for the JSON contract.

## Mutual, proximal reproduction

![Successful mutual reproduction, missing consent and an out-of-range pair](assets/physics/reproduction.svg)

These controlled panels isolate consent and radius. Fresh births also require
each parent to see the other under its own current visual settings; see
[mutual visual access](lifecycle.md#mutual-visual-access).

All panels use mature, healthy, sufficiently energized opposite-sex prey. Both
must consent to `reproduce`, within radius **2** in these illustrated cases, with line of sight,
a dry reachable route, population capacity and a free child cell. Proximity
alone does not create a child. Fresh runs preserve chosen consent through rest,
safe dry walking and turning, using a species-owned base window of five steps
and an age/health-scaled youth window. Unsafe actions, expiry or personal
ineligibility clear it; captured legacy configurations retain their rules. See
[the lifecycle schedule](lifecycle.md). Both parents must still be
eligible when the birth resolves; the window never expands mating radius.
Failure spends no birth energy and starts no cooldown; ordinary living cost
and failed explicit-attempt feedback still apply. [Mating intent](mating-intent.md)
lists the recorded failure reasons and their priority.

In the illustrated configuration, a successful birth costs each prey parent
10 energy, with no direct HP deduction. Actual birth costs are per species. The child receives configured initial energy and full configured
health. The training lifecycle mixes both parents' weights, resets child training
state and may apply the existing rare child-only mutation. The figures show body
physics; they do not display brain weights or demonstrate trained behavior.

## Daylight and what the brain can sense

![Dawn, midday, dusk and night lighting with the sunlight cycle](assets/viewer/day-night.svg)

Day–night behavior is opt-in per environment. Sunlight rises from sunrise to
midday, then fades toward sunset; species-specific night multipliers interpolate
vision radius, living cost and movement cost. Water-vision credit is still
additive. Mating radius, attack damage and resource growth keep their configured
rules. Interface light/dark mode is independent of simulation time.

Reduced sight can expose fewer targets, but does not reduce configured
`observation_top_k`, change input-vector length or add a clock/light input.
Missing target slots remain zero-padded. Current visibility, the policy's sampled
observation and the final physical outcome are different things; the inspector
shows the body step and diagnostic-sample step separately. See
[day–night rules](day-night.md), [animal inputs](observations.md) and
[agent inspection](recording.md#visual-agent-inspector).

## Change or extend the rules

Use [the field reference](configuration-reference.md) for valid values and
[geography](geography.md) for map symbols, water, flow and elevation settings.
JSON can select existing actions and mechanisms; implementing a new physical
rule requires coordinated changes to world resolution, costs/rewards, masks,
observations, persistence and viewer semantics. Follow
[world and action extensions](extending-worlds-and-actions.md), and use
[calibration guidance](calibration.md) when choosing body/energy settings.

## Provenance and maintenance

These are controlled examples, not experiment replays or evidence of learning.
Movement, energy, health, drift and birth snapshots come directly from `World.step`
with explicit actions. Visibility uses the same ray, range and occlusion rules;
the earlier interactive version was cross-checked against Python on 1,916 rays.
The static layout is generated from the current map/config. No model weights,
checkpoints, run recordings or screen captures are embedded.

Asset sources and regeneration instructions are in the
[physics asset catalog](assets/physics/README.md). The gallery covers every named
case in the explorer; target coordinates and species remain adjustable in HTML.
