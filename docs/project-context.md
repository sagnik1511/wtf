# Project context for contributors and coding agents

[Project overview](../README.md) · [Agent instructions](../AGENTS.md) · [Development](development.md)

This is maintained project context, not a transcript or experiment log. Verify
current defaults in source and the chosen JSON preset before describing a run.
Local results and running processes change independently of Git.

For diagrams matched to common questions, start with the
[visual guide](visual-guide.md). The [physics gallery](physics.md) and
[animated terrain demonstrations](geography.md#recorded-terrain-previews) show spatial
behavior and illustrative board appearance.

## Customizing or extending the setup

Selective food webs and land/aquatic/flying habitats are supported through
[`feeding`/`habitat`](food-web.md). The four-species coastal watershed explicitly
uses V8 relationship observations; most other presets retain V7. Configured
threats inform learned actions, never automatic fleeing. Optional top-level
`aquatic_resources` separates water initial quantity, capacity, growth and algae/plant
appearance; placement counts remain a subset of `resources.patch_count`. Omission
preserves shared legacy budgets and glyphs. Fresh aquatic species additionally
receive `habitat.vision`: dry targets have an extra land-radius cap of 2 from
either surface; water-to-water sight keeps its configured range. While stranded,
cap all targets at radius 2 and animal inputs to one globally nearest visible ID.
Fresh loading fills missing land_radius even in an explicit vision object;
restore preserves captured absence and older vision blocks without that field.
Legacy `water_only_vision` true still restricts target cells to water, false
stays normal, and cannot combine with `vision`. Keep habitat danger/scent and input scales unchanged; see
[aquatic sight](food-web.md#aquatic-visual-cells). Follow
[Tutorial 7](tutorials/07-food-web-and-habitats.md) for a complete local variant.


The Python namespace is `wtf`, organized by [package ownership](package-layout.md). Use `from wtf import Experiment, load_config` for the small public API; implementations live under `simulation`, `learning`, `experiment`, `storage`, `inspection` and `native`.

Start with the [customization handbook](customization.md) and [command definitions](command-reference.md) to distinguish JSON,
CLI, viewer preferences and source-code extensions. The
[complete field reference](configuration-reference.md) defines every schema
field, allowed range/choice, required status and declared default, including
all algorithm variants and terrain symbols. Meanings live in schema descriptions;
regenerate with `python -m work.build_config_reference` and check with `--check`.
New settings must update both Python validation and schema definitions.

Package **0.1.0.16** includes standard-library strict JSON only for fresh
environment text and resolved external map files, and configuration-only
`wtf validate` preflight. This adopted startup boundary adds no package dependency. Preserve the distinction between fresh defaults/raw
captured validation and between these text boundaries/checkpoint or replay
codecs. The new command adds no step-loop work and performs no model-weight
checks or GPU probes. See [input scope](configuration.md#strict-startup-configuration-validation),
[CLI behavior](running.md#configuration-preflight) and the
[validation evidence/decision](experimentation.md).

For more species, follow [the complete recipe](species.md); arbitrary names use
existing diets, exact species identity controls mating/archives and live state
stays independent. For new algorithms, follow [the policy integration checklist](extending-policies.md):
there is no dynamic policy registry today. Include creation/restore dispatch,
signatures, champion I/O, child-state reset/mutation, diagnostics, archive
explanations, viewer semantics and cross-algorithm test fixtures. Documentation
examples of an unregistered type are contributor recipes, not supported presets.
Do not infer support from a schema enum or successful constructor alone.
The [world/action extension guide](extending-worlds-and-actions.md) separates
new map symbols and action subsets from genuinely new physics/actions, including
masks, native fallbacks, reward events, replay and viewer integration.

## Optional local association

Current source supports neural V7/V8 `group_observation` for learned following
through existing movement/turning actions; maintained presets keep it absent.
Eight physical cues summarize currently visible exact-species peers with bounded
radius/count. No grouping reward, fixed leader, forced movement or shared brain is
introduced. Keep independent learner/RNG/newborn state, full visual/aquatic limits,
resolved signature compatibility and the current native capability 20. GEP uses its own
peer-role geometry and rejects the neural group option. See the
[canonical contract](social-learning.md#optional-local-groups-and-learned-following).
This is a pending source addition after the published 0.1.0.16 release.

## Non-neural GEP ownership

[GEP — General Experience Policy](gep.md) uses private bounded case memories and
one shared same-species bank, not neural weights or an optimizer. Its optional
`gep_scene` encodes all currently visible animals as fuzzy named-species bands
and overlapping interaction roles, with combined movement/geography cues.
Widths/species order enter the signature. Preserve exact physical eligibility,
visibility and read-only replay; never turn role membership into forced actions.
The species bank intentionally shares aggregated reward-derived return statistics,
not raw reward sequences, pending private windows or neural training trajectories.
Return windows attribute reward; they do not expire retained memory. Recency is
measured in completed bank updates. Retention protects the last known prototype
per represented action when capacity permits; an insufficient budget falls back
to global priority. Shared lookups exclude origins already in
private memory. Champion exports retain private cases; checkpoints retain shared
banks once. Newborns merge bounded independent parent memories and reset pending
training/RNG state; neural weight mutation skips GEP evidence. GEP does not consume
neural consequence adapters, and `learning_rate_multiplier` is inapplicable.

## Native CLI ownership

With `--engine cpp`, Python validates configuration, schedules bounded calls and
prints compact progress reports. C++ owns fresh/warm initialization, episode
execution/chaining, checkpoint restore/write, replay encoding/compression,
metrics, champion/model pools and retention. Normal CLI batches never restore a
Python world/learner or spool frames through JSONL. Explicit Python query copies
remain available for analysis. The artifact formats and read-only viewer remain
unchanged; see [native execution and ownership](native-engine.md#execution-and-ownership).

## Training capture and inference

Optional [recording profiles](recording.md#training-recording-profiles) change
capture only: full is the default, compact retains world playback with sparse
inspector samples, training-only retains metrics/checkpoints/champions without
replay. Evaluation uses full configured capture even when the source environment
has a training-only profile. `--mode evaluate --freeze-brains` disables learning
and copies same-sex parent weights at birth without mutation/crossover. Ordinary
evaluation still allows its existing crossover. Frozen policy metadata must
survive checkpoints; training RNGs and results must not depend on capture profile.
Optional `recording.record_last_episodes` selects the final K episodes of the
configured schedule before encoding (-1 all, 0 none); preserve original run IDs
and checkpoint/resume numbering. Disabled capture still wins, and early stopping
can end before the selected window. No past files are pruned.
Discarded storage-format probes remain local and Git-ignored, not runtime codecs.

## Sensory and consequence documentation

Use the [sensing handbook](learning/features.md) for current defaults, exact V7
input blocks, visual/scent worked examples and private-versus-shared ownership.
The [consequence lifecycle](learning/consequence-pipeline.md) distinguishes local
witnesses, publication, auxiliary targets, late policy routing and replay averages.
[Tutorial 6](tutorials/06-sensing-and-learning.md) is the complete configuration recipe.
Keep those pages consistent with source and link them rather than duplicating
partial feature descriptions in releases or the README.

## Fresh general consequences

Fresh configs enable missing general species/action consequences and persistent
totals; missing timing stays continuous, contexts 512 and horizon 16. Explicit
root/brain opt-outs, context/both scopes, episode timing and persistence false
remain authoritative. Raw validation and exact restore/import keep old omissions
off/context/nonpersistent. Changed input contracts require fresh or matching
brains; native genesis uses capability 17. This requested modeling default is
not evidence of higher births. Local witnesses and auxiliary objectives remain
opt-in. Fresh V7 consumers use late routing, while `consequence_integration: input`
with no adapter preserves early inputs. See [defaults and controls](social-learning.md#fresh-defaults-and-explicit-controls).

## Optional private consequence auxiliary objective

`consequence_learning.persistent_action_totals` keeps 48 species-owned general
counts outside context eviction, following the configured publication schedule.
Logical v3 consequence snapshots retain published and staged counts; legacy
imports bootstrap only available rows. PPO/masked-PPO `auxiliary_consequence`
trains a private 36-output physical-outcome head at accepted minibatches using
own rollout observations, with target-bearing consequence fields zeroed. No
foreign PPO actions/rewards are shared. Heads participate in signatures,
champions, inheritance, mutation and exact optimizer recovery. Other algorithms
reject this setting. Auxiliary PPO training falls back to CPU; see
[contracts and comparison workflow](social-learning.md#auxiliary-outcome-prediction-for-private-ppo-brains).

## Optional forward vision

Fresh species bodies default by diet to 150° for resource eaters and 210° for
prey eaters; explicit 150/180/210/360 remain available. The 210° field includes
15° behind each side. Common presets, including seaside, use predator 210° and
prey 150°; named 150°/180° comparison controls keep their explicit fields. Exact old restore/import retains captured
absence as 360°. Filter fresh targets, mates, visual history updates and local witnesses
consistently; preserve nonvisual scent/memory, local physical affordances and
mating radius/consent. Top-k cache keys must include heading and angle for a directional field.
Existing native selectors receive filtered candidates without a new kernel ABI.
Current board overlays and sampled inspector sectors use their own correct
heading/time. See [forward visual fields](observations.md#forward-visual-field).

## Mate seeking and productive offspring

Fresh reproduction uses eligible visible mates in existing V3–V7 slots and a
bounded private approach-feedback budget; see [lifecycle](lifecycle.md#learning-to-seek-a-ready-mate).
Preserve explicit nearest/zero and captured legacy omission, network dimensions,
proximal radius and mutual consent. Offspring-success lineage is the fresh
unspecified selection for both diets; keep explicit older criteria.

## Purpose and decisions

WTF — Wildlife Trial Framework — explores independently learning prey and
predators in a grid world with food, obstacles, energy, health, death and
paired male/female reproduction. Both parents must consent through `reproduce`, either in the same step or within
a configured intent window preserved through rest, turning and safe dry walking, and satisfy physical eligibility. [Reward accounting](rewards.md) covers
energy-demand penalties, failed choices and successful-parent feedback. It is an experimental ecosystem, not a calibrated biological model.
The priorities established during development are:

- Configurable experiments as JSON, with Python simulation and JavaScript rendering.
- Optional editable geography maps add swim-only rivers, fractional currents
  and elevation costs. Legacy V1 flat brains use 20 features; terrain V2 uses 32.
  Optional version 3 uses 42 inputs including local mating readiness. Current
  maintained run presets instead select compact V7, no personal history by
  default and blended scent; baseline/archive and named comparison controls retain
  their base observation versions. [Mating observations](mating-observations.md)
  describes compatibility and guarded lineage promotion. Configurable
  [top-k observations](observations.md) add 12 canonical inputs per extra slot
  in V1–V5; V6/V7 and optional histories have their own documented widths;
  the schema default remains one target per category, while presets can choose
  larger species-specific budgets.
  [Geography guide](geography.md) covers physics and saved-model compatibility.
  Landscape presets include meandering rivers, a branching delta, alpine passes
  and lake islands, with editable map JSON and generated static diagrams.
- Arbitrary named species use resource/prey/omnivore roles plus optional directed
  feeding and threat relationships. Most presets keep one resource eater and one
  hunter; the coastal watershed has four species across land, aquatic and flying
  habitats. [Species guide](species.md) and [food-web definitions](food-web.md)
  cover configuration, private brains and display colors.
- Optional [day–night cycles](day-night.md) change sunlight, species-specific vision
  and energy costs; playback derives matching lighting from saved ticks.
- Record first, play later: training can finish and exit before opening the viewer.
- Private animal brains, inherited learned weights, run-local species/sex champion archives and
  optional matching-sex champion chaining between runs. Fresh experiments retain
  best-so-far ranks by default (`promote_only_improved`); binary/XZ champion
  weights are deduplicated in the experiment's shared `champions/models/` pool.
  Optional [early stopping](running.md#stop-on-performance-plateaus) watches selected
  champion ranks for configurable species; its patience survives exact resume.
  Optional `lineage` curation tracks unique founder-family descendants and
  proven biological generations; its compact counters persist in checkpoints
  but reset between independently spawned episodes. See [saved brains](brain-library.md#select-successful-biological-lineages).
- Small disk footprints and bounded replay memory, preserving viewer features and
  numerical information. Binary replay data need not be human-readable; metrics do.
- Charts that follow the current replay step, with distinct whole-run analysis.
- Concise README with detailed guides and four-component rollout records under docs.

There are no intended universal prey/predator health, learning-rate, reproduction
or champion-selection settings: these vary by environment. Inspect the selected
preset and metadata captured with the experiment.

## Code navigation

[Source call and caller graphs](source-graphs.md) provide a generated, searchable
reference for Python, JavaScript and native components. Build with
`python -m work.build_source_docs`; keep the generated source reference ignored.
Read the static-analysis limitations before inferring runtime dependencies.


| Area | Entry points | Read when changing |
| --- | --- | --- |
| Physical world, birth/death | `wtf/simulation/world.py`, `mutation.py` | [Architecture](architecture.md), [mutation](mutation.md) |
| Current observations/caches | `wtf/simulation/perception.py`, visibility helpers in `world.py` | [Performance](performance.md) |
| Experiments and configuration | `wtf/cli.py`, `config.py`, `runner.py`, `environments/`, schema | [Running](running.md), [configuration](configuration.md) |
| Learning | `brains.py`, `brain.py`, `ppo.py`, `policy_gradients.py`, `grouped_rollouts.py`, `recurrent_ppo.py`, `qrdqn.py`, `contextual_ppo.py`, `discrete_sac.py`, `trpo.py`, `lstm_ppo.py` | [Algorithms](algorithms.md), [advanced variants](advanced-algorithms.md), [additional policies](additional-policies.md) |
| Optional native compute | `wtf/native/_kernels.c`, `_kernels_*.h`, `kernels.py`, `work/build_native.py` | [CPU kernels](native-kernels.md) |
| Brain inheritance/archive | `wtf/storage/library.py`, `runner.py` | [Saved brains](brain-library.md) |
| Replay/checkpoint formats | `recording.py`, `replay_codec.py`, `replay_io.py`, `binary_io.py`, `checkpoint_io.py` in `wtf/storage/` | [Binary storage](binary-storage.md), [recordings](recording.md) |
| Read-only playback | `wtf/server.py`, `viewer/api.mjs`, `playback.mjs`, `binary-codec.mjs`, `app.js` | [Recordings](recording.md) |
| Actual sampled animal activity | `activation_diagnostics.py`, per-brain diagnostics, `viewer/brain-activations.mjs` | [Recorded animal activations](explainability.md#recorded-animal-activations) |
| Archived-model explanation | `wtf/inspection/explanations.py`, `explainability.py`, `viewer/explainability.mjs` | [Brain explanations](explainability.md) |
| Metrics and interpretation | `wtf/inspection/telemetry.py`, `analyze.py`, viewer dashboard modules | [Analysis](analysis.md) |

The [feedback review](feedback-review.md) describes the shared physical reward
contract across environments and algorithms. Keep reward coefficients in species
JSON and avoid map-name/algorithm branches in environmental feedback; MAPPO's
documented species-mean adapter belongs in the learner delivery path.

## Semantics worth preserving

[Same-species competition](competition.md) defaults to `challenge` in fresh
runs/presets, with explicit per-species opt-out. Current source additionally has
optional `mode: preference` for same-species cell/scarce-food contention. Both
selected scores must strictly exceed the threshold plus physical gates for a
fight; otherwise preference gives priority. It forbids aggression and challenge
outputs. Keep score calibration distinct from biological need, preserve private
learners and use actual GRPO trial decision state. Native capability 20 is
required; no new observation/checkpoint score cache/replay stream is introduced. Old exact
checkpoint resumes keep their captured action menus and disabled absence. Contests finish within a step, use
ordinary damage/cost feedback and explicit displacement events, and do not grant
predation kills or kill energy. Keep failed-action and hunting metrics distinct.


World actions resolve together; death terminates an animal's experience, while
an episode time limit is a truncation. Different algorithms have different
bootstrap rules. Evaluation freezes learning and newborn mutation. GRPO trial
worlds must not change real-world controllers, RNGs or event counts. Mutated
newborns get independent mixed weights. All newborn training state resets after
paired crossover; the mutation guide describes the additional rare changes.
None of these features imply a shared species policy. See
[trial resets and independent inference batches](training-workflow-performance.md)
for group-private state, frozen model qualification, scalar fallbacks and native
workspace ownership; batching must never merge weights or action RNG streams.

Founder initialization can reuse a pristine species/sex template only while
constructing the run. Every animal must retain detached model/training state and
its original individual RNG seed; templates are discarded before learning.
Completed-step reporting may pass metrics explicitly between consumers while the
physical state is unchanged. Standalone reads stay fresh; neither observation
nor reporting reuse may assume that an unchanged tick means unchanged state.
See [initialization and reporting ownership](performance.md#founder-initialization-and-shared-reporting)
and the [phase-local mating context](performance.md#decision-phase-mating-data-and-birth-availability).

A fresh invocation, a warm start and exact resume are different operations:

- A fresh start initializes controllers using the selected config/CLI. To ensure
  no saved weights are used, inspect `initial_brain` and use species `fresh`
  selectors as appropriate.
- `--brains-from RUN_NAME` selects archived brains; `--brain SPECIES[:SEX]=CRITERION`
  chooses the group/metric and `--brain-run N` chooses a numbered archived run.
- `--no-chain-brains` returns each run to its original initialization. Chaining
  normally uses the previous run's matching species/sex champions; verify config/CLI overrides.
- `--resume CHECKPOINT` restores full saved state, unlike loading champion weights.

Binary chunks use independent keyframes plus deltas and compression. The server
reads requested chunks; the viewer retains one decoded world chunk plus bounded
supporting data. Do not decompress a whole experiment at startup. Legacy replay
and checkpoint readers remain necessary. Dynamic observation caches must account
for moved/dead/newborn animals and changed food, even when the observer stays put.

Optional `placement` selects founder inside/outside zones and exact boundary-food
quotas; it never confines later movement or resamples checkpoint bodies. See the
[layout guide](geography.md#enclosed-valley-starting-layout) and
`wtf/simulation/placement.py`. Existing configs without it preserve seeded layouts.

Optional `body.water_vision_bonus` extends only rays crossing water, with wall
occlusion intact. Cache static ray counts per world and key dynamic results by
both base radius and bonus; restore caches cold. See
[directional sight](geography.md#directional-sight-across-water).

[Physics illustrated](physics.md) links the tracked SVG cases and portable
interactive explorer under `docs/assets/physics/`. Refresh their controlled
physics snapshots with `python -m work.build_physics_docs`; they are not run
replays or evidence of learning.

New experiments use packed float32 model/optimizer storage with double arithmetic
and unchanged world precision. Optional [CPU kernels](native-kernels.md) accelerate
dense/PPO/GRU/quantile math, perception, flat-world phases and replay/dashboard
helpers, with a selectable Python fallback and no format change. The
[second report](native-kernels-v2.md) records strict type/arithmetic/cache boundaries
and native-to-native benchmarks. In this per-operation C-kernel path,
terrain-specific body physics stays Python; the standalone C++ core also ports
terrain physics. Checkpoints without precision metadata retain
float64 continuation, including future births/episodes. New warm starts convert
compatible saved weights to the new run's precision. See
[numeric precision](running.md#numeric-precision). Binary codecs narrow numeric
arrays only losslessly and preserve arbitrary counters/seeds; update Python and
JS readers together when opening new binary array tags.

## Local operations and common pitfalls

Commands run from the repository root. Use repo-relative paths in maintained docs;
when an absolute checkout example is needed, use `/path/to/wtf`. Start playback with
`./run.sh`; the default URL is `http://127.0.0.1:8000`. A catalog entry plus chunk
404 can indicate an older Python process that cannot read new binary chunks.
Current servers advertise `X-WTF-Replay-Protocol: binary-v1`; check files and API
responses before diagnosing corruption. Restart the relevant server and refresh
when updating readers. Do not assume a port or PID from previous sessions.

`results/`, `brain_library/`, `.cache/`, `.venv/` and generated benchmark outputs
are local/ignored. Read committed metadata before analyzing an active run; only
published chunks are available. Keep tests and temporary reports out of tracked
source. Intentional screenshots/GIFs belong in `docs/assets/`, with provenance.

## Reusable workflows and upkeep

[AGENTS.md](../AGENTS.md#repo-local-skills) links the repository skills. Invoke
`$wtf-analyze-run`, `$wtf-optimize`, `$wtf-release-docs`, `$wtf-reviewer`
or `$wtf-doc-sync` in a session that exposes
these skills, or ask the agent to read the corresponding `SKILL.md` directly.
They are stored in the repo, not installed into a personal global skill folder.
Each skill keeps its own instructions and UI metadata together:

```text
AGENTS.md                         Shared agent instructions
.agents/skills/
  wtf-analyze-run/
    SKILL.md                      Saved-run analysis workflow
    agents/openai.yaml            Skill display name and invocation prompt
  wtf-optimize/
    SKILL.md                      Compute, cache and storage workflow
    agents/openai.yaml
  wtf-doc-sync/
    SKILL.md                      Code-to-doc synchronization before review
    agents/openai.yaml
  wtf-reviewer/
    SKILL.md                      Independent review and coordinated fixes
    agents/openai.yaml
  wtf-release-docs/
    SKILL.md                      Versioned rollout workflow
    agents/openai.yaml
docs/project-context.md           Stable decisions and code map
```

Add scripts, references or assets inside an individual skill only when its
workflow needs them. The current skills link existing guides rather than copying
them. Optional skill-authoring dependencies belong in ignored tooling environments.

Keep this file for stable decisions, the guides for detailed behavior, release
records for implementation history and ignored result folders for measurements.
Update affected links and workflow instructions when commands/formats change.

## Reproduction and consent

The [mating-intent guide](mating-intent.md) describes consent windows, physical
gates, failure reasons and legacy defaults. [Escape and consent](escape-and-consent.md)
covers backward/sideways walking and observation version 4. Version 3 retains
mating readiness without the added consent inputs; action and input signatures
must match archived models.

## Documentation ownership

Package guides describe supported mechanics, APIs, configuration and workflows.
Release records describe adopted software/configuration changes and their tests.
Experiment identifiers, observations and campaign histories belong in ignored
results or the separate paper workspace when relevant to the manuscript.
The [calibration guide](calibration.md) is a current recommendation reference:
update supported settings and tradeoffs after evaluation, without adding a trial
log. Running or analyzing an experiment alone does not create a release.

## Python distribution boundary

`pyproject.toml` and `setup.py` build an `wtf` package and its responsibility-based subpackages;
`packaging_assets.json` whitelists maintained presets/maps/viewer/schema data.
`resources.py` resolves installed assets via importlib.resources with a checkout
fallback. Writable results and library paths belong to the current working
directory or explicit CLI arguments, never the package installation. Preserve
`wtf` commands and isolated [installation checks](packaging.md) when extending
the setup; [Ubuntu coverage](linux.md) must distinguish configured CI from passes.

## Optional tracking senses

[Visual memory and ground scent](tracking.md) are independent controls. Maintained
run presets select H=0 (history off) and blended scent. Positive history windows
remain opt-in; exact saved configs retain their documented layouts. Per-brain
`movement_history_steps` retains only personally selected sightings, with
identity matching, missing-step masks and fading last-seen estimates. Root
`scent_trails` owns sparse merged cell/species/sex deposits; per-brain
`scent_observation` chooses a blended all-animal field or legacy ordered channels,
plus a dry-path smell radius. Omitted mode preserves separated saved-brain
signatures; maintained sensory presets explicitly select blended inputs. Neither
sense provides individual scent targets or hidden world trajectories. Append
layouts participate in model signatures and inspector/XAI labels. Preserve
versioned `world.sensory_state` for exact resume and independent GRPO trials;
record only the existing sampled input vectors, not full scent maps.

The viewer's movement heatmap follows replay time using one reusable `Uint32Array`
and prior positions. Normal steps and same-chunk rewinds reuse loaded frames;
large jumps call the read-only movement-prefix endpoint, which streams saved
chunks and retains no per-frame grids. Keep prefix reconstruction and full-run
CLI analysis movement rules shared, and keep future frames out of the display.

## Artifact retention ownership

[Artifact retention](artifact-retention.md) separates latest full recovery files
from recent qualifying best-brain milestones. Periodic exports never mutate
chaining provenance. Keep all replay chunks and numbered run champion archives;
prune only newly owned retention files. Shared binary v4 checkpoint metadata
is immutable and checksummed; keep its `_metadata/` directory with the files.
Never replace exact optimizer/buffer/RNG state with warm-start weights.

## Collective sensing and persistent outcome estimates

Optional local [collective observations](social-learning.md) add 24 pooled witnessed
same-species action/outcome inputs and V7 consequence blocks of four values per
configured action after tracking/scent. Keep all policy weights, optimizers, exploration streams and
rollout/replay buffers independent. Local cues require visibility at both ends;
never infer death from an out-of-view disappearance or expose numerical rewards.
The shared empirical predictor pools own physical outcomes per exact species,
including both sexes and unsuccessful animals. Templates may set
`consequence_scope: "species_action"` to read published action-level aggregates
regardless of current state/mask; this is the fresh default. Captured legacy
omission and explicit `context` retain context lookup.
Keep scope in model compatibility. V7 single-source modes use `4A` inputs for A configured actions; `both`
concatenates general then context for `8A`. Canonical legacy layouts use 48/96;
V6 additionally expands memberships. Preserve separate confidence, no
hand-coded behavioral gates and no duplicate event collection. The derived action cache is species-owned, invalidated by publication or
continuous learning and excluded from persistence. It is an explicit population-level
training abstraction, without a claim of biological long-distance communication.

Tables persist between episodes and appear once in world checkpoint state, with
bounded local/pending histories for exact continuation. Completed CLI experiments
export one `consequences.json.xz`; `--consequences-from` imports compatible physical
contracts independently of policy weights. Freeze model updates outside training,
keep GRPO clones isolated and preserve input signatures, feature labels, schema
field definitions and sampled-only viewer decoding when changing these paths.
Replay adds no separate social-history/model fields. Keep the guide's biological
motivation, approximations and limitations explicit; learned-weight inheritance
is evolutionary computation, not acquired biological inheritance.

Substantial development updates and explicit commit/PR reviews use the repo-local
`wtf-reviewer` skill in a separate context with a stable diff. See the
[independent review handoff](development.md#independent-review-handoff). No
permanent reviewer process or custom-agent configuration is required.

Python CI gates and local review share `work.check_ci` and pinned
`requirements-ci.txt`: maintained-source Black checks, full maintained-source Pylint
checks, and a fresh portable wheel/sdist build with strict metadata
validation. Reviewers also inspect full changed-file Pylint and relevant native,
installation and documentation checks; see the
[preflight guide](development.md#python-ci-and-build-preflight).

## Observation V5

V5 is opt-in; V1–V4 remain unchanged. Keep coordinate transforms in
`wtf/simulation/observations.py`: target/mate vectors, flow, personal history and
scent rotate into the current forward/right basis. Three sensed immediate
attack/eat/swim opportunities follow consent, before tracking/social blocks.
These never mask ordinary PPO. Distinct signatures reject V4 weights; viewer
raw labels use the input frame while diagrams use recorded-heading world
projections. Preserve all optional widths and private brain ownership. See
[observation definitions](observations.md#observation-version-5).

## Observation V6

`soft_observations.py` compiles bounded immutable layout plans over canonical V5
features. V6 uses soft scalar/bearing categories, retaining exact flags. Custom
knots are validated, resolved into signatures and incompatible across different
values. Saturation is explicit; category-derived viewer coordinates are not
new world truth. Optional blocks expand too, with a 4096-input V6 guard. Keep
private auxiliary targets decoded and every encoded consequence channel zeroed
on that branch. Earlier versions remain exact. See [V6](observations.md#observation-version-6).


V6 layout plans own slotted immutable offsets and zero bases. Process-wide numeric
LRUs contain only complete scalar/knot or vector keys and immutable coefficients;
never retain animals, observations or private learner state. Scalar signed-zero
handling and raw scalar types are part of exactness. Auxiliary no-evidence
shortcuts apply only to the original target decoder, preserving extension hooks.
See [V6 performance contracts](performance.md#v6-semantic-encoding-and-auxiliary-work).


## Compact V7 and late policy evidence

Keep `compact_observations.py` the owner of numeric V7 ordering: remove derivable
distances, retain explicit presence, summarize personally seen motion and encode
four-value anonymous scent bearings. V7 action order is resolved/validated per
brain template; unlike dynamic masks, it removes only unconfigured actions.
History paths and alternate scent directions are deliberately summarized.
`late_consequence.py` owns each animal's neutral-initialized bounded residual
and private training state across all fourteen learners. Saved evidence bypasses the physical trunk, then adjusts actor
logits before final probabilities/masking. Training and sampled diagnostics must
use that same final policy; never query live evidence for an old rollout. Preserve
KL rejection atomicity, auxiliary target exclusion, birth/private ownership,
model/checkpoint blocks and archived local derivatives. Server imports stay lazy.
See [V7](observations.md#observation-version-7).


Stock V7 PPO/masked-PPO updates can use `late_ppo_batch`: immutable evidence
features are prepared once per owning rollout update as contiguous FP64 buffers;
current actor/adapter weights remain live each minibatch. Native code preserves
ordered reductions, masks and gradient accumulation; Python retains shuffle,
KL acceptance, auxiliary proposals and optimizer commits. The bounded staging is
not checkpointed. Missing extensions, non-FP32 parameters and custom hooks retain
the reference path. Inspector text simplification does not alter recorded values.


## Native experiment ownership

[The optional C++ CPU engine](native-engine.md) owns native genesis, all 14
built-in private learners, V1–V8 sensing, physical/social rules, diagnostics and
next-run champion/knowledge initialization. Python validates arguments/config,
resolves model files and retains explicit detached queries/import compatibility
and existing CLI artifact projections. Normal fresh construction and next-run
initialization do not instantiate Python worlds or learners. `--engine cpp` is
opt-in; Python remains the portable default. Optional native CUDA keeps the C++
session as owner and offloads only eligible physical dense minibatch math; the
established Python CUDA dispatcher remains a separate execution path. See
[native GPU ownership and limitations](cuda.md#native-c-session-with-optional-cuda-math).

Native state never retains a `PyObject` during execution. Each learner owns
typed parameters, optimizer/target/reference state, RNGs and temporal buffers.
Species consequence evidence is shared according to its publication schedule;
neural weights, losses and private replay/rollouts are independent. Auxiliary
outcome heads remain limited to ordinary/masked PPO. Late-consequence routing
supports all fourteen learners, including target/reference adapters, recurrent
physical-only cells and TRPO's constrained adapter parameters. Python CUDA
qualification still excludes late heads. Native CUDA permits late ordinary/
masked PPO without auxiliary heads and DQN/DDQN because objectives, late features,
residual gradients, targets, masks and Adam remain C++ CPU. Its physical-network
GPU work is per-learner, not inter-animal batching. CPU arrays stay authoritative
for curation/inheritance/XAI/checkpoints. Runtime device/workspace state is not
serialized; independent model/RNG ownership is unchanged.
[Native CUDA measurements](native-cuda-performance.md) distinguish the passed
real-device FP64 gate, longer CPU/GPU hash mismatches, matched timing, NVML memory
and profiled phases. Retain 128-thread blocks/256 MiB by default; one-seed
launch/cache tests do not justify promotion. Those T4 results use the pre-staging
ABI-1 source at `7d41666`. Current dense ABI 2 adds contiguous device outputs and
two reusable pinned host staging buffers while preserving operation order and
synchronous copies. Host CUDA API 2 accepts ABI 1/2; old hosts reject ABI 2.
Combined budgets include extra device outputs and requested pinned payloads, not
allocator/page/driver overhead. Live/peak pinned bytes are absolute runtime
gauges, and failed allocation cleans up without silent fallback. These buffers
are never serialized; no native GPU Adam/inference or async scheduling is added.
CPU-oracle/host-emulation checks are not GPU speed or execution evidence; use the
[matched staging comparison](cuda.md#compare-staging-libraries-on-kaggle).

Observation-phase occupancy, mating eligibility, spatial/scent lookups and
visibility caches are rebuilt at decision boundaries. Template layouts and
terrain are immutable structural data. Effective body settings cache per tick;
consequence-rate caches invalidate at publication. Scratch caches do not enter
checkpoints; RNGs, recurrent state, replay/rollouts and staged/published knowledge
do. Native champion snapshots may trust private update counters because Python
cannot modify live arrays. Do not apply that shortcut to Python's mutable models.

Preserve integer headings, signed zeros, mixed int/float food summation,
CPython-compatible RNG consumption and post-parent-learning child inheritance.
The native core requires FP32-stored weights and uses FP64 arithmetic; exact
legacy FP64-stored continuation uses Python. Read the native differential tests
and rebuild after C++ changes. A new policy/world/action/hook needs explicit
native support; never silently discard behavior. Package 0.1.0.16 includes the
expanded implementation; local validation and complete-workflow measurements
retain their documented platform/workload limits.

## Core lifecycle defaults and legacy capture

Fresh loaders/experiments resolve [species-owned aging, youth rewards and consent](lifecycle.md).
Checkpoint restore and `NativeExperiment.from_experiment` preserve captured
absence/legacy behavior. Keep these defaults outside `validate`, `World.restore`
and model signatures. No new observation scalar or juvenile body/stat growth is introduced. Optional
`aging.combat` adds outgoing damage growth/decline only. Combat maturity is always
explicit and separate from reproduction; age uses action-start timing and the
existing private onset. Scale hunting contributions and the competition winner's
damage, not winner strength or energy effort. Captured absence retains fixed
combat damage; see the [age-combat contract](lifecycle.md#optional-age-scaled-hunting-and-contest-damage).

## Predator champion defaults

Fresh predators use [self-sufficient lineage](strong-lineage.md). Keep original
lineage via explicit `lineage_qualification: "legacy"`, or select other criteria
in configuration. Version-2 rank metadata and compact feeding/offspring ledgers
are separate from neural inputs, rewards and physical mating. Exact old restores
must not inject fresh selection defaults.

## Mutual mating sight

Fresh reproduction requires both parents to see each other from their current
body, range and heading, with independent wall/water/night rules. Dedicated
mate cues, approach feedback, physical masks and final birth resolution share
this reciprocal gate independently of general target top-k. Explicit false or
captured omission retains prior LOS/one-way-cue behavior. No brain width,
signature or artifact format changes; native execution needs capability 17.
See [lifecycle semantics](lifecycle.md#mutual-visual-access).

## Optional mate-seeking controls

`mate_observation: "consenting"` prioritizes ready visible mates with observed
active intent, then distance/ID. `mate_progress_mode: "aligned"` adds heading
cost and credits voluntary stationary turns as well as own dry walking under
the same lifetime budget. Defaults stay eligible/distance; captured omission
retains distance. No consent, extra slots or per-cycle renewal is introduced.
See [targeting and progress](lifecycle.md#learning-to-seek-a-ready-mate).

## Retired approach feedback

Bounded prey-pursuit and per-cycle mating-progress rewards are removed from both
engines. Keep lifetime mate-progress credit, private three-value ledgers, ready-mate
observations, radius and mutual consent. Retired config keys and pursuit/cycle
checkpoint ledgers reject with archived-runtime guidance, never silent reward
changes. Historical playback events remain readable. Auxiliary consequence heads
and late adapters remain supported. See [compatibility](compatibility.md#retired-approach-feedback).
