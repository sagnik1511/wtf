# Biological additions: evidence and retirement decisions

[Experimentation register](experimentation.md) · [Documentation home](index.md) · [Current calibration](calibration.md) · [Evaluation method](evaluation.md) · [Life cycle](lifecycle.md)

This register tracks biological mechanisms and biology-inspired learning aids
that have not established a useful benefit. Its purpose is to stop repeatedly
adding complexity around unsuccessful ideas. An unsuccessful optional
handling can be removed when its continued complexity has no justified purpose;
a disabled flag is only one possible interim decision.

This is the designated decision register, not an experiment diary. Keep one
updated entry per idea, its objective, evidence scope, decision and reopening
condition. Per-seed measurements, configurations, brain provenance and playbacks
remain in ignored `results/` artifacts. Do not copy trial histories into other
guides or release notes.

## Decision states

| State | Meaning | Required next action |
| --- | --- | --- |
| Remove candidate | The feature has not justified its complexity for the intended objective, or is no longer in scope. | Define the deletion boundary and compatibility work below; implement removal as a cleanup change. It need not remain as a permanently disabled runtime path. |
| Keep optional | A useful narrower purpose or supported comparison justifies keeping the implementation. | State that purpose, keep the cost bounded and avoid claiming a broader benefit. |
| Needs evidence | The available comparison cannot isolate the feature or exposure is inadequate. | Set a bounded evaluation question and decision point. Reclassify to keep or remove; do not accumulate an indefinite backlog of dormant features. |
| Removed | Implementation cleanup and required compatibility checks are complete. | Record the replacement/control, artifact handling and documentation changes. |

Removal can be a scope/maintenance decision without claiming that a mechanism
could never work. Conversely, an experimental result is not proof that every
component of a combined treatment failed individually. **Remove candidate** is a
concrete cleanup recommendation; **Removed** is reserved for code actually deleted.

## Completed removals

### R1 — Unadopted pursuit and per-cycle mating feedback bundle

**State:** removed. **Scope:** bounded pursuit and per-cycle mating feedback. **Objective:** sustainable predator hunting, reproduction and productive
descendant recruitment.

The tested combined variant did not improve birth totals or persistence. It is
not used by common defaults, and it adds Python/native reward logic, private
recovery state, validation and maintenance. The simpler current reward behavior
remains the preferred calibration. These costs motivated removal of the
experimental bundle instead of retaining it indefinitely behind off switches.
The comparison does not establish that pursuit or cycle feedback is individually
ineffective; a separate ablation is an option only if there is a concrete reason
to keep investigating one component.

| Removal boundary | Concrete cleanup |
| --- | --- |
| Pursuit implementation | Remove the added pursuit-reward module and its Python/native step hooks, budget reset logic and live pursuit-ledger ownership. |
| Reproductive-cycle extension | Remove the experimental cycle-scope branch, cycle token and three-to-four-value migration path if retiring the complete bundle. |
| Configuration | Remove active pursuit/cycle configuration support and unused fresh-run paths; give explicit guidance for obsolete enabled settings. |
| Shared helpers | Remove helpers used only by the retired additions; retain phase/sight reuse needed by existing lifetime mating feedback. |
| Tests and docs | Remove tests solely for deleted runtime behavior; retain control-equivalence and retired-artifact handling checks. Update schema/reference and active feature guides. |
| Artifact boundary | Retain playback decoding and historical progress-event reward accounting. Do not silently resume an enabled-feature checkpoint under different reward rules. Offer an explicit archived-runtime requirement or a documented migration that starts a new experiment. Compatible brain weights can remain loadable under their normal signatures. |

**Keep:** existing lifetime mate-progress feedback, eligible-mate observations,
physical reproduction rules, predator radius three, mutual consent, and current
PPO settings. They were not removed merely because they
appear in the same simulation step.

**Reopen only for:** an isolated mechanism hypothesis with a bounded evaluation
budget and useful feeding/recruitment endpoints. Do not retune the same bundle
repeatedly without a reason to expect a different outcome.

The implementation and active schema fields are now removed in both engines.
The table above records the deletion boundary. Retired settings and ledgers reject
explicitly; historical replay reward accounting remains. See the
[exact compatibility policy](compatibility.md#retired-approach-feedback). Auxiliary
consequence heads and late policy adjustment remain supported, as requested.

## Keep optional: narrower benefits

| Feature | Supported or useful purpose | What is not established |
| --- | --- | --- |
| [Adjacent opposite-sex founders](species.md#adjacent-founder-pairs) | Increased birth frequency in the tested sparse-predator setup; useful as an encounter/spawn control. | Durable descendant recruitment or stable populations. Starting close does not keep animals close after maturity. |
| Existing control modes for comparative work | Reproduce a stated baseline or isolate a supported mechanism. | A reason to retain every rejected implementation or public preset forever. |

Optional status must name a continuing use. If that use disappears, move the
feature to a scoped removal candidate rather than preserving a dead branch.

## Needs evidence: not yet a removal verdict

| Addition or candidate | Objective and evidence assessment | Decision | What would justify reconsideration? |
| --- | --- | --- | --- |
| [Wider predator visual field](observations.md#forward-visual-field) | A matched ten-seed seaside comparison of 150°/180°/210° with prey held at 150° found no convincing kill advantage and predator extinction in every episode. See the [aggregate evidence](experimentation.md#biology-behavior-and-geography). | **Needs evidence.** Keep angle support and requested predator 210°/prey 150° fresh defaults; do not claim superior ecological calibration. | Longer matched evaluations or a new hypothesis showing repeatable hunting and descendant-survival benefits. |
| [Collective observations and shared consequence estimates](social-learning.md) | Working information exchange and retained evidence do not establish that policies use them beneficially. Current calibration guidance does not establish a reliable general survival/reproduction gain. | **Needs evidence.** Keep the existing research use explicit; decide keep/remove after an isolated evaluation instead of expanding adoption. | Matched enabled/zeroed-input checks and held-out evaluations showing better decisions and population outcomes. |
| [Auxiliary consequence prediction and late policy adjustment](social-learning.md#auxiliary-outcome-prediction-for-private-ppo-brains) | Prediction accuracy, loss reduction or changed logits alone do not establish useful hunting, mating or descendant survival. These remain experimental learning objectives. | **Needs evidence.** Retain the observation-only control for the decision; automatic promotion is not justified. | Isolated tests showing that the extra objective improves useful behavior without harming feeding, reproduction or training stability. |
| [Whole-parent inheritance instead of weight crossover](calibration.md#current-survival-oriented-flat-world-profile) | Earlier comparisons were mixed; a reliable overall ecological advantage over current crossover is not established. This is an experimental alternative, not a claim that a supported runtime selector exists. | **Do not adopt as the replacement.** Remove a trial-only implementation if it has no continuing research purpose; retain current crossover. | Parent/newborn frozen-policy comparisons on identical worlds, followed by consistent improvements in productive descendants. |
| [Youth drive, eligible-mate targeting and consent persistence](lifecycle.md) | These common controls implement motivation/eligibility semantics. Their isolated contribution to durable population replacement is not established by the recent pursuit/spawn comparisons. | **Needs an isolated causal test.** Existing common behavior is outside R1; do not remove or intensify it by association. | Isolated comparisons preserving radius, consent, food and learner settings, with readiness-time encounters and productive offspring as endpoints. |
| [Rare birth mutation](mutation.md) | Its exploration role is not established by a small number of births. Very low mutation probability gives little exposure in short screens. | **Needs sufficient exposure.** Existing exploration semantics are outside R1; trials with few/no mutations do not settle a fitness decision. | Sufficient mutation exposure, matched controls and descendant evaluation over an appropriate horizon. |

The register distinguishes **implemented mechanisms**, experimental alternatives
and evaluation status. Passing correctness, recovery or Python/C++ parity tests
proves the mechanism executes as specified; it does not prove ecological value.

## Compact evidence behind the recent decisions

The recent rolling-hills comparisons used ordinary PPO, ten matched seeds,
up to 1,500 steps per episode and the same saved species/sex brain bank. Learning
was enabled within each independent episode. Predator mating radius remained
three and mutual consent remained required. These are short warm-start screens,
not independent long-term retraining campaigns or universal parameter rankings.

### Initial proximity

| Endpoint across ten episodes | Current spawning | Adjacent predator pairs |
| --- | ---: | ---: |
| Predator births | 8 | 13 |
| Episodes with predator births | 5 | 9 |
| Predator extinction episodes | 10 | 8 |
| Episodes reaching body generation 2 | 1 | 1 |
| Predator offspring surviving at the horizon | 0 | 0 |

This supports keeping adjacent founders for a limited encounter purpose; it is
not a reason to classify them as a failed implementation.

### Learning and feedback variants with adjacent founders

The damage-reward and discount changes below are **learner/calibration controls**,
not biological mechanisms. They are included so those rejected settings are not
mistakenly proposed again as established biological improvements.

| Endpoint across ten episodes | Current settings | Pursuit + cycle credit | Predator damage reward 0 | Predator discount 0.995 |
| --- | ---: | ---: | ---: | ---: |
| Predator births | 13 | 10 | 11 | 10 |
| Predator offspring that reproduced | 1 | 2 | 0 | 0 |
| Predator extinction episodes | 8 | 9 | 10 | 8 |
| Kills | 488 | 500 | 486 | 467 |
| Feeding energy coverage | 73.3% | 73.4% | 73.3% | 71.4% |
| Predator offspring surviving at the horizon | 0 | 0 | 0 | 0 |

Each treatment was compared with the same control; there was no combined
zero-damage/high-discount treatment. The pursuit/cycle arm changed both feedback
controls together. The baseline used predator damage reward 0.05 and discount
0.98; other PPO settings were retained.

The feedback arm generated positive pursuit rewards and renewed mating credit,
so its outcome was not caused by the feature being inactive. Its offspring
reproduced in more cases, but total births and persistence did not improve.
All ten predator children in that arm eventually starved. More kills or more
progress reward therefore cannot substitute for measuring successful recruitment.

Keep the current calibration. The evidence does not establish that these settings
could never help after longer training or under a different ecology. Reopen them
only with a specific new hypothesis, rather than repeatedly adjusting constants
without an endpoint.

Detailed local evidence is in the corresponding `comparison.json`,
`protocol.json` and `feedback_evidence.json` files under the ignored rolling-hills
comparison directories in `results/`. Those local files are not website assets.

## Current controls after removal

| Handling | Control to retain |
| --- | --- |
| Bounded pursuit | Removed; omit `species.<name>.pursuit` entirely. |
| Per-cycle mating approach credit | Removed; omit `species.<name>.reproduction.mate_progress_scope`. Lifetime budgeting remains. |
| All mate-approach shaping | Set `species.<name>.reproduction.mate_progress_reward: 0`; retain physical mating rules. |
| Adjacent founders | Omit `species.<name>.spawn`, or use `mode: "random"`. |
| Experimental predator damage reward 0 | Retain the evaluated control coefficient 0.05 for this profile. |
| Experimental predator discount 0.995 | Retain the evaluated control discount 0.98 for this profile. |

These are changes to the relevant fields of an existing configuration, not
replacement species/reproduction objects. They affect new experiments; exact
checkpoint continuation uses its captured rules. Do not change old artifacts or
silently reinterpret an enabled-feature checkpoint as a control run.

## What is not a failed biological addition

Aging, energy budgets, terrain effort, daylight, visibility, competition and
physical reproductive constraints define the environment being studied. Some
intentionally reduce survival or make reproduction harder. Assess their
correctness, information boundaries and intended modeling role separately from
whether they increase population counts.

Likewise, scent, observed movement history, rare mutation and social information
are not proven useful merely because they resemble biology, and are not proven
useless merely because one ecosystem collapses. An isolated comparison is needed
for a benefit claim. This register does not remove aging, widen mating radius,
relax mutual consent or roll back existing sensory defaults.

## Retirement and maintenance rule

For each feature, choose keep, evaluate or remove. Disabled is a useful temporary
control, not a substitute for a deletion decision.

Before removing an optional implementation:

1. State its intended benefit and choose endpoints before tuning: useful feeding,
   energy coverage, descendants that become productive parents and extinction,
   alongside effects on the other species.
2. Verify the feature is active and test it separately on matched conditions.
   Keep starting banks and learning budgets comparable; use enough exposure for
   rare events and report uncertainty across seeds/banks.
3. If relevant comparisons show no useful net benefit, stop promoting or tuning
   the variant. When it has no justified remaining purpose, record a removal
   candidate with an actual deletion boundary, rather than keeping it disabled
   indefinitely.
4. Weigh remaining research/modeling value against maintenance, runtime, memory
   and storage costs. Implement the selected cleanup, then change the entry to
   **Removed** with the preserved control and compatibility behavior.
5. Preserve old replay reading and checkpoint semantics, or provide an explicit
   migration/rejection path. Never silently drop a captured behavior on resume.

For future additions, update this register when evidence is negative, mixed or
insufficient. Record the tested scope, decision and reopening condition. Update
[calibration](calibration.md) only when a better supported recommendation exists;
an ecological experiment alone is not a software release.
