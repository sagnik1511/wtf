# Behavior and learning analysis

[Project overview](../README.md) · [Playback](recording.md) · [Algorithms](algorithms.md)

Commands in this guide run from the project root.

The viewer's **Behavior & learning** panel analyzes the entire selected saved
run, including frames after the current playback position. It compares early
and late windows and reports sampled learning activity. Analysis reads one
committed playback chunk at a time, never restores a brain or advances the
simulation, and writes nothing from the playback server. It is computed once
when a run is opened in the viewer. Existing recordings work immediately.

To save a reusable JSON report (all runs by default):

```sh
.venv/bin/python -m wtf.inspection.analyze results/EXPERIMENT --brief
.venv/bin/python -m wtf.inspection.analyze results/EXPERIMENT --run 1 --window-steps 250
```

The default output is `analysis.json` inside that ignored results folder.
Time windows expand automatically to keep at most 120 windows per run.
The read-only API is `/api/recordings/{id}/runs/{run}/analysis`.

| Statistic | Meaning |
| --- | --- |
| Animal-steps | One animal alive at the start of one observed step; controls for changing population |
| Productive feeding | Eat attempts that actually gain energy / observed eat attempts |
| Hunting success | Kills / observed attack attempts; hit success also counts nonlethal hits |
| Movement success | Successful moves / observed move attempts, including blocked attempts |
| Energy coverage | Energy gained from food or prey / living, known action and reproduction energy demand |
| Starving time | Animal-steps starting at zero energy / observed animal-steps |
| Reward per animal-step | Reconstructed event reward including death penalties / animal-steps |
| Birth/death rates | Observed births or deaths per 1,000 animal-steps |
| Completed lifespan | Mean age at death; living animals are censored and reported separately |
| Occupied grid fraction | Distinct recorded occupied cells / all map cells |
| Learner updates | Positive per-animal diagnostic counter changes after its first sample; inherited counters are excluded. Neural learners count their updates; GEP counts completed case updates, not gradient/optimizer steps. |
| GRPO signal | Fraction of sampled new groups with identical returns, plus groups with a positive return |
| Policy entropy | Entropy divided by log(action count); 100% means uniform probabilities on sampled states |
| Reproduction energy | Newborn energy grants minus both parents’ reproduction costs for paired births (one parent for legacy birth events); these grants can sustain populations without better feeding |

For [GEP](gep.md), action scores are similarity-weighted observed returns, not
probabilities; policy-entropy interpretations do not apply. Its retained cases
explain which evidence contributed, not a causal plan or proof of better behavior.
Use [GEP matching inspection](gep.md#inspect-replay-and-saved-memory-predictions)
for input/output analysis and distinguish live species knowledge from a private
champion archive.

The energy-input budget separates opening stored energy, energy gained through
feeding/hunting, and newborn grants. An energy-coverage ratio below one means
food intake did not cover the measured demand; initial and newborn stores can
fund the remainder. Missing terminal actions can omit some action costs, so
action coverage is reported. Age at death is a descriptive mean of completed
lives, not an unbiased survival estimate.

Coverage flags identify missing frames and terminal actions. Behavioral rates
use consecutive frames only; sampled event counts and learning updates are
lower bounds. A large jump in the sampled GRPO group counter cannot recover
earlier group returns, so only the latest group is classified. Initial samples
establish counter baselines, preventing offspring from being credited for their
parent's optimizer work. No training settings are changed by analysis.

Early/late differences can reflect inheritance, age, food availability and
survivor selection. Optimizer activity proves that updates ran; it does not
prove useful learning. To establish improvement, freeze policies and compare
trained, fresh and random controls across matched held-out seeds, reporting
results separately for each species.


## Pipeline feature checks

Report version 2 retains the previous behavior fields and adds experiment-wide
context plus `species.NAME.feature_checks`, both overall and in time windows.
The analyzer streams one replay chunk at a time. It never restores a checkpoint,
loads neural weights, creates an environment or runs inference.

```text
Captured configuration + run summaries + champion indexes + file sizes
  └─ experiment: coverage, episode trends, promotion provenance, artifact footprint
Saved adjacent world frames + events
  └─ species checks: age/health, generations, harm, mating, sunlight, movement
Saved diagnostic samples
  └─ input availability, conditional predictions, masks, auxiliary/adapter/XAI evidence
```

| Check | Recorded evidence | Interpretation boundary |
| --- | --- | --- |
| Configuration | Actual captured species, learner, V1–V8 layout, top-k, view angle and optional feature settings | Configured is different from observed or useful |
| Aging | Damage by cause; senescent animal-time; aging loss compared with the configured private onset and increment after other harm | Requires seed and adjacent frames; no missing events are interpolated; verifies software physics, not biological realism |
| Life cycle | Captured youth/persistence settings, mean youth drive, sex/generation animal-time, maximum body generation, founder/descendant death causes, nominal maturity and mating-health fractions | Newborns on the final frame count toward maximum generation but add no animal-time; survivors are censored |
| Reproduction | Existing attempt/failure reasons, successful parent choices and birth rates | Central maturity age is not randomized readiness, cooldown, energy, proximity or mutual consent; intent windows prevent a simple attempts-to-birth conversion |
| Sensory inputs | Expected versus recorded input width, finite values, sampled nonzero movement/scent/witness/general/context blocks and available confidence | Nonzero input activity is not causal reliance; absent diagnostics remain unavailable; V6 memberships are not decoded as raw numerical confidences |
| Conditional predictions | Mean complete saved action-probability vectors for low energy, visible threats/hunters, mating/attack opportunities and senescence | Sampled predictions on post-step states, not the probabilities used for the preceding action; opportunity/threat flags require a supported recorded layout |
| Policy masks | Probability mass on actions marked invalid in the saved mask; invalid/incomplete probability-vector counts | No mask is reconstructed from an omniscient world; ordinary PPO remains unmasked; Q-values are not treated as probabilities |
| Auxiliary/late heads and XAI | Numeric latest-update metric samples, recorded logit adjustment activity and hidden-layer sample counts | Repeated unchanged update counters do not add training-metric samples; weights are never loaded; these measurements do not establish fitness improvement |
| Environment | Day/night animal-time, choices and outcomes; actual movement-block reasons, swim/drift/terrain-energy and contest events | Sunlight bins describe saved-time exposure and changing populations; a missing legacy block reason stays unspecified |

Low energy means at most 30% of the species energy capacity. In V8, a positive
recorded `Threat ... present` cue enters `visible_threat` for every diet,
including hunters and omnivores, following the configured threat relationships.
Legacy `Predator ... present` cues retain `visible_threat` for resource eaters and
`visible_hunter` for hunters; their historical meaning is not relabeled. This
uses sampled observation flags, not hidden nearby animals or inferred food edges.
Day/night uses
`night` for zero sunlight, `low_light` for positive sunlight below 0.5, and
`bright` otherwise. Physical-cost/reward reconstruction uses effective circadian
living/movement costs at the action's starting tick. This corrects analysis for
day/night environments without changing simulation or playback.

The root `experiment` section reads all completed `summary.json` episodes,
including those omitted by recording profiles or `record_last_episodes`. Its
early/late comparison uses the first/last `min(10, max(1, completed // 3))`
episodes. Birth rates pool available animal-time from summary lifespans and
censored survivors; if an episode lacks these records, the pooled rate is
unavailable. Recorded detailed behavior remains under `runs`; summary-only
episodes have no invented replay results. `--run N` restricts both scopes.
Artifact sizes remain experiment-wide even with `--run`, because checkpoint and
model pools can be shared. A completed training-only experiment can therefore
be analyzed without replay.
`summary_available` distinguishes a missing legacy summary from an empty one;
when missing, `completed_episodes` is null. Missing outcome dictionaries or
missing species population keys remain null; a present empty cumulative births,
kills or deaths dictionary records zero events.

Champion indexes report strict promotion events and source body generation
separately from model generation. A long-lived founder can win because its
randomized decline started later; lifespan rank alone does not demonstrate
reproductive fitness or stronger learned avoidance. Artifact footprints use
compressed stored file sizes, not RAM or decoded size. The CLI includes these
sizes; direct API calls opt in with `include_artifacts=True`. The default API
report stays invariant under lossless replay recompression. Existing `analysis*`
reports are excluded. Scanning indexes and file sizes does not decompress model
or checkpoint blobs. Older missing metadata stays unavailable.

`--brief` prints a compact terminal summary; `analysis.json` retains the detailed
checks and denominators. Existing viewer/API behavior fields remain usable;
extra audit detail is available in JSON without adding new viewer controls.

## From recorded behavior to an assessment

The report can show behavior changes and optimizer activity. A separate matched evaluation is needed to test whether learned policies perform better.

![From recorded behavior to an assessment](assets/diagrams/from-recorded-behavior-to-an-assessment.svg)

## Best-brain input and output behavior

The repository-local `wtf-analyze-run` skill extends an analysis with
observation-to-action response patterns for each species and available sex-specific
champion. It starts with the saved conditional prediction summaries, then uses
bounded frozen inference on selected archives when useful. This is an analysis
workflow, not an additional analyzer CLI flag or automatic `analysis.json` field.
See [archived brain explanations](explainability.md#archived-comparison) for the
existing model-probing interface and its limits.

Useful comparisons include hunger versus feeding/hunting, threat direction versus
escape/turning, mate opportunity versus approach/reproduction, and scent/history
versus movement. Reports include counts and missing contexts, distinguish policy
probabilities from Q-value ranks, and separate recorded actions from sampled
next-decision predictions. Species and champion provenance remain explicit.

Early/middle/late replay windows show historical prediction patterns. Comparing
early and late saved brains on the **same observations and masks** tests saved-model
response change; comparing one final brain on different early/late observations
shows response to changed inputs. Initial weights and historical recurrent memory
cannot be recovered from a final archive. Missing earlier artifacts or replay
remain unavailable, and changed responses alone do not demonstrate higher fitness.
New matched-world evaluation still requires an explicit request.

## Terrain measurements

Terrain records add swim attempts/success, current-driven cell moves and terrain
energy demand. Walking success excludes swim strokes and forced drift. Demand
includes successful swim/climb charges and water maintenance; drowning damage
uses the existing damage-taken reward accounting. Drowning deaths are separate
from predation/starvation, and terrain CSV files include their total. A nonlethal
attack followed by drowning is not a predator kill. See [geography](geography.md).

## Reproduction decisions and failed actions

Per-step dashboard selectors include failed action attempts, reproduction attempts
and successful reproducing parents per attempt. A successful paired birth counts
as two successful parent choices and one child. The ratio is missing when no
attempt occurs. Older telemetry without these fields displays missing values.
Analysis reconstructs [reward accounting](rewards.md), including energy demand,
failed attempts and each parent’s birth reward. Terminal failed choices carry a
small event so death does not hide their action or penalty. Legacy recordings
without that information retain their existing action-coverage limitations.

## Comparing policies and configurations

See [evaluation methods](evaluation.md) for frozen policies, matched starting
conditions, offspring-specific measures and uncertainty across seeds.

## Movement arrival heatmap

The viewer sidebar's **All-species movement** section includes an all-animal
movement heatmap; **All-species heatmap** opens its larger view. Per-species maps
are available in **Metrics dashboard**.
It follows the replay through the current step, including backward seeks, while
the other behavior tables summarize the full saved run. Seek to the final frame
for all-run counts. Stationary time, newborn placement and frame gaps do not add
heat, and unknown routes are never reconstructed.

Forward playback and local rewinds reuse the loaded chunk with one integer grid
and prior animal positions. Larger jumps use a matching validated aggregate or
rebuild a prefix by streaming saved chunks through the requested frame on the
server. Its [small aggregate cache](performance.md#replay-query-lifetime) shares
competition counts without retaining decoded frames. No per-frame heatmap history,
extra replay fields or whole-run browser buffer are required. The independent
CLI analysis report still supports its full-run heatmap. See the
[tracking guide](tracking.md#replay-time-movement-heatmap) and
[viewer specimens](viewer-visual-reference.md#movement-memory-and-scent).
