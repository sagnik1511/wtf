# Mating intent and proximal reproduction

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Configuration](configuration.md) · [Observations](observations.md) · [Rewards](rewards.md)

Mating is a learned decision subject to physical eligibility and mutual consent.
Common per-species intent windows let animals coordinate choices across steps
while resting, turning or moving safely. [Youth drive](lifecycle.md) scales the
window and successful-parent reward. Reproduction remains explicitly chosen.

## Consent state

![Consent state and physical gates](assets/diagrams/mating-intent.svg)

Fresh experiments default to base `intent_steps: 5`,
`intent_persistence: "safe_movement"` and a youth peak of 15 steps. Each species
can override these values; see the [complete lifecycle configuration](lifecycle.md).
An eligible explicit `reproduce` choice grants a duration based on current age
and health. Repeating that choice refreshes it. Rest, safe successful habitat-suitable movement
and turning preserve its deadline without renewing it. Blocked or habitat-unsafe movement, eating, attacking and challenging cancel it.
Land-body water movement remains unsafe; aquatic water movement and flying
movement follow their configured habitat suitability. Acute harm/forced river
movement interrupts turning/walking consent. Physical ineligibility clears intent.

No action other than `reproduce` creates consent. Expired intent cannot produce a
birth; another parent must independently consent within the window. Explicit
`rest_only` and legacy captured configurations retain the historical cancellation
rules. Legacy omitted duration means one-step consent; fresh omitted duration
resolves to five. Existing weight signatures and observation widths are unchanged.

Both parents must still be alive, same-species/opposite-sex, mature, off cooldown,
healthy, sufficiently energized, in a suitable habitat, within radius, and connected by
mutual current visual access and a valid habitat-suitable route. Land pairs use
dry cells; aquatic pairs use water; flyers use either. See [habitat rules](food-web.md#land-aquatic-and-flying-movement). Fresh
`require_mutual_visibility: true` checks both parents' own range, field, water
credit and wall ray; explicit false or captured absence retains the prior LOS
rule. The pair needs free child space and species
population capacity. Checks resolve after movement, combat and metabolism.
A birth consumes both intents, debits energy from both parents and starts both
cooldowns. Children begin without consent and mix both parents' weights with
the existing fresh training-state and rare mutation rules.

Successful parents receive their own youth-scaled birth reward and ordinary
energy-cost feedback on the birth step, including a parent currently resting,
turning or walking safely. A failed explicit
`reproduce` choice retains the configured failed-action penalty, including while
awaiting consent. Waiting with `rest` has its ordinary living cost. There is no
new penalty, proximity bonus, free birth or distant-mating exception.

## Failure reasons and inspection

Every unsuccessful explicit reproduction choice emits `mating_failed` with an
actor and one deterministic `cause`. The event is saved with playback events;
the inspector displays each living animal's last reason and remaining intent.
The offline analyzer's species/window `mating_failures` dictionary and dashboard
telemetry retain counts by cause. They do not change the reward formula.

| Cause | Meaning at resolution |
| --- | --- |
| `parent_died` | The attempting animal died before the birth phase |
| `disabled` | Reproduction is disabled or unconfigured |
| `immature` / `cooldown` | The animal's actual age/clock is not ready |
| `low_health` / `low_energy` | A personal resource gate fails |
| `in_water` | The attempting animal is in water |
| `population_cap` | No species population capacity remains |
| `no_nearby_mate` | No same-species, opposite-sex animal is within radius |
| `blocked_route` | Nearby candidates fail wall LOS or the dry-route rule |
| `mate_not_visible` | Reachable candidates fail reciprocal current sight when mutual visibility is required |
| `mate_unavailable` | A reachable candidate has already paired this step |
| `mate_not_ready` | Reachable candidates fail personal eligibility |
| `awaiting_consent` | Ready reachable candidates have no active consent |
| `no_birth_space` | A willing pair cannot place a child |

Personal gates take priority, followed by population capacity and candidate
checks. This is one diagnostic reason per explicit attempt, not an exhaustive
list of all failed predicates. Animals carrying pending intent without a new reproduce choice do not emit
additional attempt failures. Sampled recordings can omit events between saved
frames; record every step for complete failure counts. Before/after-birth state
can change which candidate reason is reported under contention.

`mating_intent_until_tick` and `last_mating_failure` are per-animal state, saved in
JSON/binary checkpoints and replay field tables. Old checkpoints default to no
intent; old recordings remain readable. Model weight formats are unchanged.
Version-3 remains the existing 42-input layout (at k=1); intent counters and
failure strings are inspector state, not extra neural inputs. The mask checks
physical opportunity, including mutual sight in fresh runs, without assuming
or reading future partner choices. The mask and final birth checks do not
depend on general target top-k selection.

Same-step reproduction success ratios are reported as unavailable for persistent
intent, since a birth can consume consent from a previous step. Use births,
explicit attempts and failure-reason counts rather than interpreting
`2 * births / current-step reproduce choices` as a probability.

Deterministic lifecycle, checkpoint and playback tests verify the mechanism.
Ecological stability requires separate behavioral evaluation.

Version 4 also exposes local consent to the brain; see [escape and consent](escape-and-consent.md).
