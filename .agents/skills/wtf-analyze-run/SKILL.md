---
name: wtf-analyze-run
description: Analyze saved Wildlife Trial Framework runs, best-brain observation-to-action responses, temporal learning evidence, lifecycle and feature coverage without starting new training.
---

# Analyze a saved WTF experiment

Work from the repository root. Read [analysis semantics](../../../docs/analysis.md)
and the relevant parts of [project context](../../../docs/project-context.md).

Resolve the supplied run name/path; inspect its metadata, captured configuration,
completion status and available numbered runs. Do not substitute the current
preset for the configuration actually used. Read captured environment JSON
verbatim: `load_config` is a fresh-run normalizer and can fill newer lifecycle
defaults that an old run did not use. Distinguish experiment folders from
individual runs. Inspect champion provenance/chaining when continuation matters.

Use the existing analyzer instead of reimplementing replay decoding:

```sh
.venv/bin/python -m wtf.inspection.analyze results/EXPERIMENT --window-steps 250 --brief
# Add --run N for a single numbered run.
```

The CLI writes `analysis.json` inside the ignored experiment folder by default.
For a read-only investigation call `wtf.inspection.analyze.analyze_recording` directly
or use the existing read-only API; see the analysis guide. Stream committed chunks
and report partial coverage for writing/sampled recordings. Never load every
frame or restore all model weights merely to summarize behavior.

Start with the report's `experiment` section: completed episodes versus recorded
playbacks, cold/warm start or recovery, changing seeds, early/late aggregate
outcomes, champion promotion ancestry and stored artifact sizes. Summary-only
episodes cannot support within-episode action or sensory claims. Keep model
promotion generation separate from actual body generation. Do not load model
weights or recovery blobs for these checks.

For each species read `feature_checks` overall and in time windows. Check aging
harm-law coverage/mismatches and founder/descendant deaths; maturity/health and
failed-mating reasons; input-layout validity and sampled movement/scent/witness/
consequence availability; conditional action probabilities, recorded masks,
auxiliary/late-adapter evidence and sunlight/terrain/contest activity. Missing
samples are unavailable, not zero; nominal maturity is not complete physical
eligibility. Use the captured configuration to state which features are disabled.
Input activity does not prove causal use, conditional predictions are sampled
post-step outputs rather than actions taken, and unchanged seeds do not make
co-evolving policies a controlled evaluation. Randomized senescence onset can
confound lifespan champion selection; distinguish onset luck from useful behavior.

## Best brains and observation-to-output evolution

As part of learning/behavior analysis, follow
[best-brain response analysis](references/brain-behavior.md). Identify actual
species/sex champions and their selection/provenance, then explain which observed
contexts favor which actions, with sample counts and missing-data limits. Start
from saved conditional predictions; use bounded read-only frozen inference on
selected archived brains when it adds evidence. Loading selected weights for
this step is separate from the no-weight summary analyzer above.

Compare disjoint early/middle/late windows and available episode/champion stages.
Keep recorded animal predictions separate from archived champion probes. Where
early and late weights exist, compare them on the same compatible observations
and masks to distinguish input-distribution shifts from saved-policy changes.
Where they do not, explicitly report that limitation; final weights cannot
reconstruct opening weights. Report probability changes for policies and value
ranks/margins for Q learners, never invented Q probabilities. No new training or
simulation/evaluation runs are authorized by this workflow.

Compare early/late windows and distributions across available runs. Useful
species measures include population, survival/extinction, births/death causes,
productive feeding/hunting success, starvation/energy coverage, action/reward
trends, learning updates and mutations. Normalize event counts by animal-steps
where available; growing populations alone can increase totals. Do not invent
missing samples or convert absent predictions into zero probability.

State observations, plausible explanations and unresolved causes separately.
Survival and kills alone do not prove learning: changing seeds, inherited weights,
reproduction, changed physics and simultaneous opponent learning confound them.
Recommend matched frozen-policy comparisons across held-out seeds when useful;
run new experiments only when requested. Lead with the meaningful findings and
specific next configuration choices, with measured values and coverage limits.

Keep run-specific findings in the reply and structured artifacts under ignored
results. Do not append experiment histories to package guides or release notes.
The paper workspace may retain observations when requested. After relevant
analysis, update current calibration recommendations only when supported;
record the scope and tradeoff rather than a trial log. An analysis task alone
is not a software rollout.
