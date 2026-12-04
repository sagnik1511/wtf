# Biological additions: evidence and retirement decisions

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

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


## Removal candidates: decision outstanding

### R2 — Optional aligned mate progress

**State:** removal candidate, pending user decision; still implemented as an
opt-in control. **Objective:** useful mating orientation, productive descendant
recruitment and sustainable generations. Eligible targeting and distance-only
lifetime progress remain the common controls.

A corrected ten-seed, four-arm same-bank comparison isolated consent priority
from alignment. Consenting-only matched baseline predator outcomes. Aligned-only
and combined each reduced predator births 25→18, descendant parents 8→4,
generation-2 episodes 5→4 and generation-3 episodes 1→0. The paired birth change
was −0.7 per episode (exploratory 95% paired-seed bootstrap interval −1.4 to −0.1).
Predator extinction fell from 10/10 to 9/10 with alignment, but prey extinction
remained 10/10 and productive recruitment did not improve. This one fixed bank
does not establish universal harm.

Both aligned arms were rerun after correcting same-step forced-motion credit;
unaffected distance controls were reused. The corrected outcomes matched the
prototype aggregates, so that defect was not exercised by these seeds. All 88
births in the final four-arm comparison passed reciprocal-current-sight and
radius audit; correctness is separate from benefit. See [the consolidated family](experimentation.md#biology-behavior-and-geography).

The corrected result does not justify promoting alignment. Do not silently
remove it as documentation maintenance, or retain it indefinitely without a
decision. Obtain the user's removal decision; if cleanup is chosen, use the
following boundary:

| Removal boundary | Required handling if removal is chosen |
| --- | --- |
| Runtime and configuration | Remove the optional aligned scoring/turn-credit branches and active `mate_progress_mode: "aligned"` choice in Python/native code, schema and guides. Retain eligible/distance behavior, mutual sight, ordinary consent and the nonrenewing lifetime budget. Consent-priority targeting is a separate decision. |
| Recovery | Do not silently reinterpret an aligned best-cost ledger as distance. Reject captured aligned checkpoints with archived-runtime guidance, or offer an explicit new-experiment migration; preserve exact distance/omitted-mode recovery. |
| Models and playback | Preserve normal compatible brain loading and historical `mate_progress` / `ready_alignment` event decoding and reward accounting. Do not change archived data merely to remove an active branch. |
| Checks | Retain distance-control equivalence and artifact rejection tests; remove tests only for deleted active behavior, then verify Python/native parity and current documentation. |

**Reopen only for:** a concrete new hypothesis or different starting-bank/context
that justifies a bounded comparison with productive descendants as an endpoint.
No new experiment is authorized by this register. Defaults and calibration are
unchanged while the decision is outstanding.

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
| Wider predator mating radius | A ten-seed matched warm-start seaside screen with mutual sight/consent gave 25→32 predator births at radius 3→5; 15 radius-5 births used distances above 3. | Descendant parents fell 8→7 and both species went extinct in every world. The paired birth interval includes zero. Keep the radius configurable for controls; do not promote 5 as a sustainability improvement. |
| Prey aggression disabled, with food/path contests retained | In the matched warm-start seaside screen, 211/640 prey founders reached maturity versus 155/640, and 91 versus 54 retained breeding health/energy on dry land at that point. Competition deaths fell 83→8. | Prey births stayed at one; only one offspring matured and none reproduced. Predator descendant parents fell 8→1. Keep this a narrow survival calibration, not a global default or coexistence claim. |
| Wider prey mating radius | At predator damage 7/radius 3, ten paired seaside seeds gave one prey birth at radius 4 versus none at radius 2; the parents were 2.83 cells apart. Mutual sight/consent were retained. | No prey offspring matured or reproduced; all prey went extinct. Mature founders and reserves were identical. Keep radius 4 as a local encounter-range control; do not promote it as a sustainability improvement. [Scope and measurement](#wider-prey-mating-radius-under-low-predator-damage). |
| Existing control modes for comparative work | Reproduce a stated baseline or isolate a supported mechanism. | A reason to retain every rejected implementation or public preset forever. |

Optional status must name a continuing use. If that use disappears, move the
feature to a scoped removal candidate rather than preserving a dead branch.

## Needs evidence: not yet a removal verdict

| Addition or candidate | Objective and evidence assessment | Decision | What would justify reconsideration? |
| --- | --- | --- | --- |
| [Wider predator visual field](observations.md#forward-visual-field) | A matched ten-seed seaside comparison of 150°/180°/210° with prey held at 150° found no convincing kill advantage and predator extinction in every episode. See the [aggregate evidence](experimentation.md#biology-behavior-and-geography). | **Needs evidence.** Keep angle support and requested predator 210°/prey 150° fresh defaults; do not claim superior ecological calibration. | Longer matched evaluations or a new hypothesis showing repeatable hunting and descendant-survival benefits. |
| Observed-consent mate priority | In the same ten-seed fixed-bank ablation, consenting-only matched baseline predator births (25), descendant parents (8) and generation outcomes; prey births also matched (1). | **No demonstrated benefit in this bank.** Unpromoted opt-in control; keep separate from the aligned-feedback removal decision. | A distinct, bounded hypothesis/context showing useful response and productive recruitment rather than merely changing target identity. |
| [Collective observations and shared consequence estimates](social-learning.md) | Working information exchange and retained evidence do not establish a reliable survival/reproduction gain. Earlier local configs inherited a nonsocial baseline; their opt-outs are not evidence of consequence harm. | **Benefit needs evidence.** General knowledge and persistent totals are fresh modeling defaults by request; local witnesses and richer objectives remain explicit choices. Evaluate efficacy separately from that modeling decision. | Matched enabled/zeroed-input checks and held-out evaluations showing better decisions and population outcomes. |
| [Auxiliary consequence prediction and late policy adjustment](social-learning.md#auxiliary-outcome-prediction-for-private-ppo-brains) | Prediction accuracy, loss reduction or changed logits alone do not establish useful hunting, mating or descendant survival. These remain experimental learning objectives. | **Needs fitness evidence.** Late routing is the requested fresh V7 default, not an experimentally established fitness gain. Keep explicit input routing as a matched control; auxiliary prediction remains optional. | Isolated tests showing that the extra objective improves useful behavior without harming feeding, reproduction or training stability. |
| [Whole-parent inheritance instead of weight crossover](calibration.md#current-survival-oriented-flat-world-profile) | Earlier comparisons were mixed; a reliable overall ecological advantage over current crossover is not established. This is an experimental alternative, not a claim that a supported runtime selector exists. | **Do not adopt as the replacement.** Remove a trial-only implementation if it has no continuing research purpose; retain current crossover. | Parent/newborn frozen-policy comparisons on identical worlds, followed by consistent improvements in productive descendants. |
| [Youth drive, eligible-mate targeting and consent persistence](lifecycle.md) | These common controls implement motivation/eligibility semantics. Their isolated contribution to durable population replacement is not established by the recent pursuit/spawn comparisons. | **Needs an isolated causal test.** Existing common behavior is outside R1; do not remove or intensify it by association. | Isolated comparisons preserving radius, consent, food and learner settings, with readiness-time encounters and productive offspring as endpoints. |
| [Rare birth mutation](mutation.md) | Its exploration role is not established by a small number of births. Very low mutation probability gives little exposure in short screens. | **Needs sufficient exposure.** Existing exploration semantics are outside R1; trials with few/no mutations do not settle a fitness decision. | Sufficient mutation exposure, matched controls and descendant evaluation over an appropriate horizon. |

The register distinguishes **implemented mechanisms**, experimental alternatives
and evaluation status. Passing correctness, recovery or Python/C++ parity tests
proves the mechanism executes as specified; it does not prove ecological value.

### Aquatic shore and stranding vision

**State:** needs evidence; adopted as a requested modeling choice, not a measured
survival intervention. Fresh aquatic `habitat.vision` limits dry target cells to
radius 2 from either observer surface, retaining normal water-to-water reach.
While stranded it also caps all sight at radius 2 and animal inputs to one
globally nearest visible identity. The [sight contract](food-web.md#aquatic-visual-cells)
retains separate resource slots, physical eligibility, navigation danger and
legacy captured controls.

No matched survival/reproduction evaluation isolates this revision. Earlier
three-chain GEP matching/return-window comparisons used captured legacy
`water_only_vision: true`; their outcomes remain unchanged and cannot establish
the new surface/stranding rule's benefit or harm. Reconsider the default only with
a bounded, matched-seed evaluation that measures water return, stranding losses
and sustained recruitment, separately from representation/compatibility tests.

### Aquatic founder placement

**State:** keep existing paired spawning; water-interior relocation remains an
experiment-only control, without a new runtime mode or preset promotion.
The coastal GEP starting configuration already uses adjacent opposite-sex fish
pairs. The control therefore compares that existing placement with interior
pairs and an unpaired ablation that randomizes only male fish positions while
retaining female anchors and all nonfish positions.

Three matched fresh ten-episode training chains per arm, at 1,500 steps per
episode, gave mean fish founder lifespans of 180.5 / 223.5 / 133.6 steps for
current pairs / interior pairs / unpaired fish. Total births were 7 / 1 / 2;
fish went extinct in all 30 episodes of every arm. Interior placement improved
founder lifespan in two chains and slightly reduced it in the third; its birth
change was positive in one chain and negative in two. This does not establish
a recruitment benefit despite longer pooled founder survival.

Interior pairs retained their identities, headings and relative offsets, with
all cells within Euclidean radius 2 of either endpoint water-filled and unblocked.
The trials preserved damage, current aquatic vision, maturation, mating radius,
mutual visibility/consent and resource placement. Each startup intervention left
brain/body/RNG state untouched; private/species GEP memories started identically
fresh per chain and then evolved separately within each arm;
three chains, rather than 30 independent learning replicates, bound the evidence.
Twenty-five-step readiness/mate-cue samples are sparse observations, not exact
counts of mating opportunities. These placement comparisons do not isolate a
vision-rule effect or compare GEP with neural policies.

Keep interior placement local until matched checks show useful adult contact,
offspring recruitment and sustained populations, rather than founder longevity
alone. There is no unused production implementation to remove. See the
[current calibration](calibration.md#aquatic-founder-placement).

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

### Prey maturity and preserved health

Ten matched world seeds, one fixed A2C-prey/masked-PPO-predator starting bank,
up to 1,500 steps and no champion chaining compared three single-factor arms.
Alignment was off; mating radii stayed prey 2/predator 3 with reciprocal current
visibility and mutual consent. Existing learners, spawns, resources and all other
settings were held fixed. All 30 playbacks remain local; all 63 births passed
reciprocal-sight/radius audit. Reproduction's consent implementation was unchanged.

| Measure | Current | Predator damage 25 | Prey unprovoked aggression off |
| --- | ---: | ---: | ---: |
| Founders alive at randomized maturity, of 640 prey | 155 | 173 | 211 |
| Founders above breeding health at maturity | 79 | 81 | 132 |
| Founders healthy, energetic and dry at maturity | 54 | 56 | 91 |
| Prey births | 1 | 0 | 1 |
| Prey offspring reaching maturity | 0 | 0 | 1 |
| Prey descendants becoming parents | 0 | 0 | 0 |
| Prey competition deaths | 83 | 124 | 8 |
| Prey predation deaths | 482 | 426 | 516 |
| Prey starvation deaths | 59 | 63 | 92 |
| Predator births | 25 | 16 | 20 |
| Predator descendants becoming parents | 8 | 2 | 1 |
| Predator starving animal-steps | 4.40% | 3.79% | 3.53% |
| Predator extinction episodes, of 10 | 10 | 9 | 10 |

All prey went extinct in every arm. Maturity uses each first captured randomized
deadline, not nominal age 300; health is strictly >32, energy >=30 and >parent
cost, and dry position is checked separately. Post-step first-maturity measures
do not establish partner availability, consent, space or capacity. Offspring
maturity is censored at the horizon; the sole mature offspring in the aggression-
off arm lacked combined reserves/dryness at maturity and never reproduced.

**Narrow useful result:** aggression off improved first-maturity reserves by
3.7 founders per episode (exploratory paired-world-seed 95% bootstrap interval
1.8 to 5.8). It retains food/path contests and all predator rules. More survival
did not increase births; lower predator recruitment prevents a general
sustainability recommendation. Keep it optional for the stated objective.

**Unpromoted control:** damage 25 barely changed mature founders with reserves
(54→56; paired +0.2 per episode, exploratory interval -1.8 to 2.0), while births
fell. A full-health 40-HP prey hit for 25 is left at 15 HP, below the strict >32
breeding threshold; existing physics has no recovery. Reduced lethality can
shift death causes and leave survivors reproductively ineligible. This mechanism
is not proof of every downstream behavioral cause. No new branch is needed or
retired: attack damage remains an ordinary supported configuration field.

These results are conditional on one starting bank, with both species learning
within episodes. They do not prove better learned policies, cold-start fitness,
or effects on other maps/algorithms. Do not transfer them to ordinary PPO by
association. Keep common presets unchanged and do not add another biological
mechanism solely because a calibration screen failed to sustain generations.

### Wider prey mating radius under low predator damage

A separate ten-paired-seed seaside screen compared prey radius 2 versus 4,
keeping predator radius 3 and damage 7 in both arms. Mutual current visibility,
mutual consent, eligible mate cues and distance-only feedback were unchanged;
alignment was off. Both species retained aggression and food/path contests.
Each episode started from the same saved A2C-prey/masked-PPO-predator bank,
with learning enabled and no champion chaining, up to 1,500 steps. This is not
a controlled test of damage 7 versus 25/40 or an independent-policy-bank study.

| Measure | Prey radius 2 | Prey radius 4 |
| --- | ---: | ---: |
| Prey births | 0 | 1 |
| Prey births with parent distance above 2 | 0 | 1 |
| Prey founders alive at randomized maturity, of 640 | 206 | 206 |
| Prey founders healthy, energetic and dry at maturity | 67 | 67 |
| Prey offspring reaching maturity / becoming parents | 0 / 0 | 0 / 0 |
| Prey extinction episodes, of 10 | 10 | 10 |
| Predator births / descendants becoming parents | 16 / 4 | 16 / 4 |
| Predator extinction episodes, of 10 | 10 | 9 |

The additional birth used parent separation 2.83 cells and valid reciprocal
sight/consent. The child starved at age 324, before its own recorded maturity
age 325. A nominal age-300 cutoff would misclassify that outcome. The paired
mean birth gain was 0.1 per episode (exploratory paired-world-seed bootstrap
95% interval 0 to 0.3); nine pairs had no birth change. No sustained recruitment
is established. One surviving predator at the horizon is not viable coexistence.

Saved post-step mate-opportunity prediction samples rose 2→12, with reproduce
probability roughly 9.1%→9.3%, close to the overall 9.2%. These sparse diagnostics
do not establish causal policy responsiveness or action-time probabilities.
Wider proximity cannot replace health, energy, view alignment and consent.
First observed maturity health/energy/dryness uses each captured randomized
deadline and remains distinct from full physical pairing eligibility.

All founder bodies/resources and initial model provenance matched, effective
configurations differed only in prey radius, and all 33 births across both arms
and species passed reciprocal-current-sight/radius replay audit. All 20 playbacks
are retained locally. Keep common radii 2/3 and current calibration unchanged;
radius 4 remains a separate local comparison, not a promoted default. No new
runtime branch needs retaining or removing: radius is an existing parameter.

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

## Local group observations and learned following

**State:** keep optional for bounded association studies; sustained reproduction
and coordinated following need more evidence. **Objective:** give independent
brains visible same-species geometry they can use through existing actions,
without rewarding proximity or forcing animals to group.

A three-seed-chain, three-episode-per-arm ordinary-PPO comparison, capped at
1,500 steps,
used matching founder predictions and zero initial weights for the eight new
columns. Within-chain episodes are correlated, and the incrementing world-seed
sequences overlap across the three separately initialized matched chains. Treat
these as descriptive paired results, not nine independent replicates.
Prey/predator animal-steps increased by 10.15%/15.81%, but prey survival
improved in only two of three seed pairs. Prey births changed 4→3 and predator
births 0→1. Predators were extinct at every episode end, so this does not establish
population replacement, descendants that reproduce or learned coordination.

Keep maintained presets and calibration unchanged. Reconsider promotion only
with more matched seeds, frozen-policy controls and productive descendant and
association measurements; distinguish learned following from incidental proximity.
The optional geometry stays bounded and has no persistent peer history. See
[mechanics and compatibility](social-learning.md#optional-local-groups-and-learned-following).

A separate local mating-curriculum test retained group inputs, ordinary PPO,
all feedback settings, prey/predator mating radii 2/3 and mutual visibility/consent.
Three matched seed chains trained 30 episodes per arm, up to 1,500 steps each.
The treatment used ten mature adjacent-pair starts facing one another, ten
normal-age adjacent-pair starts and ten normal ordinary starts. No consent or
initial health/energy grant was forced. Ordinary controls used normal starts
throughout. Assisted starting ages make raw training ages incomparable; the
ordinary-world evaluation is the transfer test.

Across 90 training episodes per arm, prey births rose 10→91 but predator births
fell 30→23. With the existing sex-specific lineage champions and each arm's
consequence tables frozen, five matched held-out ordinary worlds per trained
chain produced zero births and extinction of both species in every evaluation
(15 worlds per arm). Completed mean lifespans were prey 781→795 steps and
predator 382→381. Existing evaluate mode uses deterministic argmax, so these
results test dominant actions, not sampling from a frozen PPO distribution.
The five worlds share each trained policy; there are three training clusters,
not fifteen independent training replicates. Initial weights/worlds matched,
native learner updates were zero, and frozen-state checks passed.

**Curriculum decision:** do not promote this local assistance procedure as a
mating solution or add it to maintained presets. More assisted training births
did not establish transferable dominant mating behavior. Frozen stochastic
policy evaluation remains untested; the experiment does not establish whether
training failed to change reproductive probability. No public curriculum setting,
new biology rule or software release was introduced.

## Optional juvenile and senescent combat damage

**State:** optional mechanism; adopted local seaside PPO-prey/GEP-predator
survival calibration. **Objective:** weaker juvenile and late-life outgoing
damage, with combat maturity explicitly separate from reproductive maturity.
The [current values and scope](calibration.md#seaside-ppo-preygep-predator-survival-profile)
are the recommendation for that mixed-policy setup, not a global default or
bundled-preset promotion.

Two 200-episode co-evolving training chains on the same seed sequence compared
the preceding fixed-damage GEP configuration with juvenile-plus-senescent damage.
The age-combat chain reached 1,500 steps in 189 episodes versus 34 in the prior
analysis; prey births increased 183→516 and mean completed prey age 255→490 steps.
Predator births fell 1,266→252. Both species remained at the episode end in only
41 of 200 age-combat episodes; 148 ended with predators but no prey. Longer
persistence is not established indefinite coexistence or improved learned fitness.

Current detailed playback covers only the final ten episodes. Replay audits found
351 juvenile and 72 senescent hunting-hit contributions consistent with the
configured damage bounds; early kills were lower and prey extinction later.
Those checks establish observed feature use, not a separate effect of youth
versus senescence. The original fixed-damage result directory is no longer
available for reinspection; baseline aggregates come from its previously completed
analysis. Multiple independently initialized chains and frozen-policy tests remain
necessary for broader efficacy or transfer claims.

Keep this scoped calibration for further work. Remaining constraints include
prey maturity/mate encounters, weak conditional mating choices and permanent
injury below the breeding-health gate. No recovery mechanism, health-threshold
change, mating-radius change or new combat-age observation is adopted by this
decision. See the [mechanics and shape-preservation contract](lifecycle.md#optional-age-scaled-hunting-and-contest-damage).
