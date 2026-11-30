# Best-brain observation and response analysis

Use this procedure for a saved-run learning assessment. It complements the
streamed analyzer; it does not add fields to `analysis.json` or a new CLI mode.
Read [analysis semantics](../../../../docs/analysis.md) and
[explanation limits](../../../../docs/explainability.md) as needed.

## Evidence and champion selection

Inspect captured configuration, summaries, replay coverage and champion indexes
before loading weights. Resolve the actual configured champion criterion and
species/sex entry, then report criterion, source episode/body ID, body generation,
promotion/model generation and weight identity. Describe "best" as best under that
rank, not universally optimal. A carried champion can be unchanged across episodes:
deduplicate its referenced weights and do not describe every index as new learning.
Keep all configured species distinct; diet determines which behavioral questions
are relevant. Separate sexes first, and identify any deliberate pooled summary.

The saved winner may differ from the selected replay animal. Distinguish:

- **Historical animal predictions:** saved diagnostic inputs and outputs from that
  animal's then-current brain, possibly after its latest learning update.
- **Archived champion responses:** fixed saved weights evaluated on chosen recorded
  observations. These are model probes, not reconstructed historical choices.
- **Observed outcomes:** recorded actions, events and survival/reproduction. Their
  alignment and coverage differ from sampled next-decision predictions.

An end-of-episode export is not necessarily the episode's opening brain. Initial
weights need an actual initial artifact, valid chain source or explicit snapshot.
Recovery retention may have removed earlier weights; never infer them from the
final model, weight filenames or a generation counter. If the winner is present in
replay, inspect its own diagnostic samples; otherwise label the reference animals
whose observations supply probes. Do not substitute another species/sex winner.

## Observation-to-output response patterns

Start with `runs[*].species.NAME.feature_checks.prediction_conditions` overall
and in windows, including sample counts and mean action probabilities. These
existing conditional means pool sampled animals of that species: they are not
champion-specific, mutually exclusive groups or necessarily matched controls.
For additional patterns, stream committed chunks with existing `chunk_path` /
`load_chunk` readers; retain bounded aggregates and a small representative probe
set, not full episode frames. Decode feature names from each saved model signature
using `wtf.inspection.explainability.feature_names`; never use hardcoded V7 offsets
for another layout or interpret soft memberships as physical units.

For each species, ask the conditions supported by its actual observations:

| Input context | Response to examine |
| --- | --- |
| Low versus adequate energy, comparable visible food/prey | Eat/attack/pursuit versus rest; wasted attempts versus productive feeding |
| Visible threat near/front versus absent, comparable health | Escape/turn/lateral movement; threat-directed versus threat-avoiding movement |
| Seen prey, distance/bearing and attack opportunity | Orient/pursue when distant versus attack when physically possible |
| Ready visible mate, readiness/intent and nearby opportunity | Approach/turn, reproduce or rest; distinguish presence from eligibility and consent |
| Scent/history direction, strength/freshness/confidence | Turning or movement aligned with the sensed bearing; anonymous scent never identifies a specific animal |
| Visible water, elevation, sunlight or body decline | Swim/avoidance, climbing cost, low-light choices and age-dependent responses |
| Local witnesses, general/context consequences and late adapter | Changes in action preference, confidence/support and bounded logit adjustments |
| Same-species neighbor and contest opportunity | Challenge versus movement/rest, and recorded damage/food/path outcomes |

Treat these as questions, not required instincts or assumed improvements. Use
observed ranges and presence/eligibility flags. Keep key confounders comparable:
hunger, heading, age, health, opportunity, mask, sex and environment conditions.
Report nonexclusive conditions and sparse/empty cells. Do not infer the absence
of a threat from an unsupported layout. Avoid averaging signed bearings across
opposite directions into a fictitious straight-ahead target.

For policies report complete finite action vectors, mean probability, top-choice
share and entropy when available; distinguish sampling probability from chosen
action frequency. For DQN/DDQN/QR-DQN report action values, ranks and best-minus-
runner-up margins, not invented probabilities or softmax confidence. Value scales
can drift, so compare rankings and outcomes as well as raw scores. Analyze masked
PPO only with compatible recorded masks; report eligibility rates separately so
mask changes are not mistaken for learned preference changes. Ordinary PPO stays
unmasked. Deduplicate carried samples by episode, animal ID and diagnostic tick;
do not count the same held diagnostic once per rendered frame.
Use the diagnostic timestamp and its recorded inputs; join body/context values
only at that timestamp, not a later playback body paired with a held sample.
State whether averages weight samples, animals or episodes; repeated samples
from one animal are correlated and are not independent experimental replicates.

Use frozen inference for selected champions when weights and observations exist.
`prepare_model` + `explain_model` support one compatible observation at a time;
`ExplanationStore.explain` is the existing bounded run/animal/frame adapter when
its species/sex archive selection matches the requested comparison. Its returned
`recorded_predictions` belong to the replay animal, not the loaded champion.
Inspect its reported criterion/source rather than silently accepting an archive
fallback. For early/late model comparisons choose each exact artifact explicitly;
the convenience adapter alone does not select arbitrary temporal snapshots.
Resolve shared weights through existing `read_model` references, not direct JSON
array assumptions, and check full input/action/signature compatibility.

Use local input sensitivity as supporting evidence, not the sole interpretation:
a saturated input can matter despite a small local derivative. Inspect complete
feature groups and several representative observed states. If using frozen
counterfactuals, alter semantically valid groups coherently: directions, presence,
soft-category memberships and dependent cues must remain consistent. Preserve
unrelated values and the recorded mask, and call the result a local model probe,
not a feasible counterfactual world. Do not infer biological causality from input
ablation. Late-consequence models need their final adjusted logits as well as base
logits/adjustments; auxiliary estimates alone do not prove policy use. Recurrent
archived explanations reset prior memory to zero: label this limit and prefer
recorded recurrent-state evidence for actual temporal behavior.

## Evolution from start to end

Separate **within-episode** time from **across-episode** training/champion progress.
Use disjoint early/middle/late tick windows, or early/late windows for short runs,
and state their boundaries. Record counts, diagnostic coverage, represented
animals/generations and masks in each. Do not compare windows composed of radically
different states without saying so. Summaries alone support outcome trends, not
within-episode input-to-output claims. If only the last episodes were recorded,
"early" means earliest available replay, not the beginning of training.

Where compatible early and late weights actually exist, use the **same reference
observations** and masks for both. Include a small balanced selection from both
early and late states, not just end-state survivors:

| Frozen weights | Early-state reference observations | Late-state reference observations |
| --- | --- | --- |
| Earliest available brain | Response baseline | Response to changed states |
| Latest/best brain | Policy change on the same early inputs | Policy change on the same late inputs |

Column-wise differences isolate saved-model response differences on fixed inputs;
row-wise differences show sensitivity to different inputs. Neither alone proves
better survival, hunting or reproductive fitness. If the same weight identity is
carried across runs, report no saved weight change. If earlier weights are absent,
report historical sampled prediction trends and final-model probes separately;
mark the fixed-input temporal weight comparison unavailable. Never use the final
brain to fabricate its earlier behavior.

Also separate founder versus descendants, survivor selection, imported knowledge,
optimizer updates, offspring mixing/mutation, opponent evolution and world-seed
changes. Brain comparisons across different input/action contracts are unsupported;
report separate strata rather than padding, truncating or remapping weights.
A claim of improved fitness still needs authorized matched frozen-world evaluation
on multiple seeds. Skill invocation alone does not authorize new simulation runs.

## Compact findings and resource limits

Provide a small response table per species/sex (pool only with justification):
condition/contrast, sample count, dominant outputs and probability/rank difference,
early-to-late change, and uncertainty/coverage. Include a few concrete input/output
examples with episode, animal and diagnostic tick. State the distinction between
"prefers attack when prey are reachable" and unsupported claims about an animal's
intentions or plans. Finish with which cues appear used, ignored or unresolved,
and whether the evidence suggests state change, policy change or improved fitness.

Use a conditional-response heatmap and early/late difference plot when they make
patterns clearer; show denominators/missing cells and keep incompatible score
scales separate. A network diagram alone does not answer these questions. Small
text tables suffice for sparse runs. Save run-specific derived data/figures only
under ignored results/cache (paper only when requested), never general guides.

Prefer the no-weight analyzer first. For deeper probes set and disclose a bounded
sample budget, for example at most 64 observations per selected model spread over
windows and available contexts, and report the selection method/omitted contexts.
This is a probe sample, not an unbiased population estimate. Load only the selected
models, process large archives sequentially, reuse prepared read-only models and
release chunks promptly. Do not restore optimizers/RNG/replay buffers, train,
advance a world, rewrite archives or enlarge recording settings for this analysis.
