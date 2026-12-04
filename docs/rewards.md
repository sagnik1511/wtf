# Rewards, costs and training loss

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Configuration](configuration.md) · [Architecture](architecture.md) · [Analysis](analysis.md)

The [cross-environment feedback review](feedback-review.md) maps the supported
controllers and geography presets to these shared rules, documents current
coefficient scales and explains the distinction between raw feedback and
MAPPO's training reward.

The environment returns a reward for each animal’s transition. Q algorithms use
it in value targets; policy algorithms use it in returns/advantages and their
own losses. The environment does not directly assign a neural-network loss.
MAPPO retains its existing species-mean training reward aggregation. Evaluation
and random mode record feedback but do not update weights.


## Optional age-combat damage

With explicit [`aging.combat`](lifecycle.md#optional-age-scaled-hunting-and-contest-damage),
juvenile/senescent outgoing hunting and competition damage is scaled before harm
is capped and attributed. Damage-based feedback therefore follows actual reduced
harm; reward coefficients and action/contest energy effort are unchanged. There
is no age-combat reward bonus or new observation input. Existing presets retain
the fixed-damage behavior unless this optional block is added.

## Physical costs and learning feedback

Reward accounting describes the consequence without spending the body’s energy a second time. Only training mode updates controllers.

![Physical costs and learning feedback](assets/diagrams/physical-costs-and-learning-feedback.svg)

## Configuring feedback

[Food-specific energy values and reward multipliers](food-web.md#food-value-and-reward-accounting)
are configured separately from the coefficients below. They scale the actual
source-specific energy-gain feedback, without forcing an action or multiplying
unrelated damage/offspring terms. Habitat movement multipliers and stranding
costs use the same demand/harm accounting.


Edit each `species.<name>.rewards` object. Example coefficients (configure them per species and preset):

```json
"per_energy_cost": -0.01,
"failed_action": -0.05,
"per_offspring": 1.0
```

These fields are optional; omission means zero for that component. Energy and
failure coefficients must be nonpositive; the birth coefficient nonnegative.
Existing food, damage-dealt, damage-taken and death coefficients still apply.

| Component | Accounting |
| --- | --- |
| Energy demand | Living, walking/swim attempts, attack attempts, successful swim/uphill costs, water maintenance and successful reproduction cost × `per_energy_cost` |
| Failed action | Once per unsuccessful walking (forward/backward/sideways), `swim`, `attack`, `eat` or `reproduce` choice × `failed_action` |
| Successful birth | Each parent's `per_offspring` scaled by its [youth drive](lifecycle.md), minus energy-demand feedback |
| Harm/death | Actual damage and death use existing configured penalties, including starvation, drowning and [per-species aging](physics.md#optional-aging-and-life-cycle) |

Demand is the configured cost before energy is floored at zero. This makes
exhausting actions costly even when reserves cannot cover them. Reward accounting
does not debit the body twice: physical energy spending and scalar learning
feedback are separate. A failed swim can incur its normal attempt cost, but no
successful-stroke or climb cost. Rest and turns have no failure penalty, while
living demand still applies. There is no survival bonus or passive proximity
bonus; eligible dry mate approaches can earn the bounded lifetime credit
[described below](#ready-mate-approach-feedback).

A move must actually occur; forced current drift does not rescue a blocked move.
An attack succeeds when it deals positive damage, even without a kill. Feeding
must gain positive resource energy; eating at full energy is unsuccessful.

## Reproduction decisions

Both same-species, opposite-sex parents must consent through `reproduce`: in the
same step by default, or overlapping configured [mating-intent windows](mating-intent.md)
while resting. Delayed-consent parents receive their birth feedback at birth.
Distance, mutual current sight in fresh runs, habitat-suitable route, maturity, strict health threshold,
energy, cooldown, population capacity and a free reachable birth cell all remain
required. Each parent can participate in one birth per step.

Failed reproduction produces no child, takes no reproduction energy and starts
no cooldown. It receives the failure penalty plus normal living-cost feedback.
A successful parent receives its configured `per_offspring` reward, less its
energy-demand penalty. Omission means zero; the current `ppo` preset uses +3.
Children still mix both parents’ weights, start with configured body health and
energy, and may receive the existing rare child-only mutation. Their optimizer
and temporal training state starts fresh. Newborns do not learn on their birth step.

Maskable PPO hides reproduction when physical checks already make it impossible.
The read-only mask does not predict another animal’s simultaneous choice, combat
or the outcome of an unsampled maturity window. Thus an offered action can still
fail. Other algorithms may choose an unavailable action and learn from failure.

## Compatibility and interpretation

Adding `reproduce` changes the action output signature. Old champion weights
without this output cannot initialize the updated presets. Use fresh brains or
an exactly compatible action list. Old checkpoints remain readable, but their
old controllers cannot choose reproduction and will not reproduce automatically.
Most presets use V7; the four-species coastal setup uses V8 relationship cues.
Both include maturity, sex, cooldown, consent and opportunity
cues, plus configured movement/scent and fresh default general consequence inputs. Use the
[complete V7 contract](learning/v7-observations.md); earlier layouts belong to
[the historical reference](archive/observation-layouts.md).

These coefficients provide feedback, not evidence that a policy has learned.
Mutual reproduction is harder than automatic birth and population stability is
not guaranteed. Compare frozen policies across held-out seeds; tune costs and
rewards in JSON rather than treating larger training rewards as proof of better
survival or hunting. Restart training processes to adopt code changes; saved
configs retain their own coefficients.

All [escape walking actions](escape-and-consent.md) use the same movement
effort, terrain costs and failed-action reward as forward walking.

## Ready-mate approach feedback

Fresh reproduction settings give each animal a lifetime approach-reward budget
(`mate_progress_reward`, default 0.5). Distance-only progress remains the default. New minimum-cost dry actions toward
a mutually visible, personally ready mate earn bounded credit only while both
animals are ready. Optional `mate_progress_mode: "aligned"` adds heading error
to distance and can also reward stationary voluntary turns; ordinary walks keep
their existing event cause and aligned turns use `ready_alignment`. Repeated return to the same best distance/cost does not earn again; no consent
cycle or target switch renews the lifetime budget. Aligned credit is interrupted
by forced displacement, contest movement or drift in the same step, including
after successful walking. Distance-mode behavior is unchanged.
No consent is invented and no mating radius is widened. Nonzero `mate_progress`
events carry the actual reward; zero or captured legacy omission disables it.
See the [exact gates, formula and recovery ledger](lifecycle.md#learning-to-seek-a-ready-mate).
This is additional shaping, not a new action, biological health cost or delayed
offspring reward. Self-sufficient offspring affect champion ranking separately.

## Retired experimental feedback

Bounded prey-pursuit rewards and per-cycle mating-progress renewal have been
removed. Lifetime ready-mate credit remains. Historical `pursuit_progress` events
remain readable and counted by the analyzer; current simulations no longer emit
them. See [compatibility](compatibility.md#retired-approach-feedback) and the
[decision register](biological-feature-decisions.md).
