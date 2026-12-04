# Working on WTF

WTF means **Wildlife Trial Framework**. Start with
[project context](docs/project-context.md); read the relevant guide linked there
rather than loading every document or result into context.

## Project boundaries

- The Python namespace is `wtf`. Keep implementations in the responsibility-based subpackages documented in [package layout](docs/package-layout.md). Preserve the lazy root API and use current imports in public commands, tutorials and extension examples.

- Python provides the reference engine and public API; optional C++ owns built-in
  CPU experiment execution: native genesis/chaining, fourteen neural learners plus
  non-neural GEP, V1–V8
  sensing, physical/social rules and diagnostics. Plain JavaScript owns saved-run playback. Keep training
  independent of the read-only viewer/server. See [native execution](docs/native-engine.md).
  Native CLI execution and artifact IO stay C++; Python validates controls and
  displays small reports. File restore/save, replay compression, metrics, pools and
  retention must not require Python world/learner projections or JSONL spools.
  Explicit detached queries/legacy helpers remain separate.
  Native batches must not call Python per animal/step; keep private model/optimizer/RNG
  ownership, FP32 storage/FP64 arithmetic and existing artifact contracts. Native
  optional CUDA dense ABI 2 accelerates only eligible per-learner physical NN
  minibatch forward/backward (PPO/masked PPO without auxiliary heads, DQN/DDQN,
  including late adapters). Keep world/RNG/objectives/late gradients/masks/KL/
  Adam/inference/artifacts on C++ CPU and arrays coherent before consumers.
  Current host CUDA API 2 accepts dense ABI 1 baselines and ABI 2; old hosts
  reject ABI 2. The established Python CUDA ABI remains 3. ABI 2 adds contiguous
  device outputs and two reusable pinned host buffers per workspace; synchronous
  copies and arithmetic order stay unchanged. Budget extra outputs and requested
  pinned payloads, release them on eviction/failure, and never silently fall back
  to unbounded/pageable staging. No async pipeline, GPU Adam or shared model state
  is introduced. Shared bounded runtime backend/workspaces survive session replacement but are
  never serialized. Other native learners stay CPU; all-ineligible CUDA rejects.
  Native GPU selection is training-only; evaluation/random use CPU. Native GPU
  Adam/inference/inter-animal batching remain unsupported. Python CUDA
  ABI 3 and its defaults remain separate. CPU-oracle ABI tests must report
  actual_cuda false and never establish NVIDIA parity/performance. Legacy
  FP64-stored continuation and Python execution overrides use the Python engine. New unsupported features reject explicit C++ execution. Detached Python query copies never mutate native state.
- Environments belong in `environments/*.json`, validated by `wtf/config.py`
  and `environment.schema.json`. Prefer CLI selectors for run-specific brain
  initialization; avoid hardcoding a result path into Python.
- Keep exploratory JSON variants under ignored `environments/local/` or results.
  Promote adopted, supported settings into common maintained preset names, with
  compatibility notes and checks. Preserve unrelated controller/terrain contracts.
- Species names are arbitrary configuration keys. Use diet for prey/predator
  behavior and exact species identity for mating, metrics and champions; avoid
  hardcoded `prey`/`predator` names in generic paths.
- Fresh loaders/experiment constructors resolve common per-species aging, youth
  reproductive reward/window schedules and safe intent persistence; see
  [lifecycle](docs/lifecycle.md). Keep defaults outside checkpoint validation and
  restore/native import. Captured legacy absence retains old behavior. Preserve
  network dimensions/signatures; drive is reward/consent scheduling, not an added
  observation or logit bias. Species own all constants; newborns keep existing
  age-zero/full-health rules. Safe actions never create or renew consent.
- Fresh unspecified selection for both diets defaults to self-sufficient lineage; see
  [the qualification contract](docs/strong-lineage.md). Preserve explicit alternative
  criteria and legacy checkpoint rules. Keep proof/offspring ledgers private to
  curation, deduplicate both-parent credit and never compare unlike rank policies.
- Fresh runs default to learned same-species challenges. Preserve explicit
  `competition.enabled: false`, old checkpoint menus and raw validation semantics.
  Default action/menu normalization must match Python and native genesis; V7
  signatures change with menus, so never silently pad saved weights.
- Fresh paired reproduction requires reciprocal current visual range, heading
  field, directional water credit and wall LOS through
  `reproduction.require_mutual_visibility: true`. Apply the same rule to dedicated
  mate cues, existing approach feedback, physical masks and final birth resolution;
  general target top-k membership is irrelevant. Exact captured absence/false
  retains legacy LOS semantics. Keep the checks RNG-free and read current state
  after movement/turning; use `mate_not_visible` for reachable but unseen mates.
- Animals retain independent controllers and random streams. GEP additionally
  shares bounded reward-derived species case statistics, not raw reward sequences
  or neural training trajectories; see its ownership contract below. Birth requires an eligible same-species male/female
  pair consenting through `reproduce` (overlapping configured intent windows
  in fresh runs, preserved through rest, safe dry movement and turning) and mixes their parameters into an independent child with fresh training
  state. Rare birth mutation changes only that child. Preserve RNG isolation
  and exact checkpoint continuation when changing these paths. Champion pools,
  model loading and run-to-run chaining are species/sex-specific; never substitute
  a known opposite-sex winner for an unavailable group. Fresh experiments retain
  best-so-far ranks and only replace a champion on strict improvement, including
  existing tie-breakers. Keep old-checkpoint resume behavior explicit. Champion
  metadata is JSON; version-3 weights use a shared content-addressed binary/XZ
  pool. Preserve legacy artifact loading and relative-path portability.
- Optional training recording profiles affect capture only; evaluate/random resolve them to full configured capture. Preserve metrics, champion exports and recovery retention independently. Explicit frozen evaluation copies same-sex parent weights at birth without crossover, mutation or learning; ordinary evaluation retains crossover. Checkpoint the frozen policy and preserve legacy defaults. See [training/inference](docs/running.md#train-without-replay-then-record-inference).
- Terrain is opt-in. Preserve flat observation version 1 (20 inputs); terrain
  version 2 has 32 inputs and a distinct model contract. Optional version 3 adds
  mating readiness for 42 inputs, with terrain padding on flat maps. These sizes
  assume default `observation_top_k: 1`; each extra slot adds 12 inputs. Include k
  in model compatibility and preserve nearest-only legacy signatures. Version 4
  appends three local consent signals (45 inputs at k=1); preserve versions 1–3.
  Version 5 uses forward/right spatial encoding and three attack/eat/swim
  opportunity inputs (48 at k=1); keep V1–V4 exact. Project optional memory and
  scent consistently, without changing their internal world state. Ordinary PPO
  remains unmasked; viewer diagrams use the recorded heading to recover world
  coordinates, and model signatures reject cross-version weights. V6 adds soft
  semantic categories over V5 cues; resolved knots enter signatures, flags stay
  exact, saturation is explicit, and every encoded consequence channel must be
  zeroed for private auxiliary prediction. Preserve V1–V5 and the V6 input cap. Preserve
  RNG-free observation/mask eligibility and reject incompatible saved weights.
  Keep map geometry in
  metadata, not repeated frames. GRPO may share read-only geography, while bodies,
  obstacles, RNGs and transient observation caches remain independent. Record
  final death positions after drift rather than inferring one-cell movement.
- Fresh resource-eating bodies default to 150-degree fields; prey-eating bodies
  default to 210 degrees. Preserve explicit angles and captured legacy omission
  as 360 on restore/import. Normalize only
  fresh config/genesis, not low-level geometry fallbacks or existing run chaining.
- Maintained run presets use V7 compact numeric observations, optional personal
  history disabled by default and blended scent; explicit legacy controls remain available. Preserve V1–V6 artifacts.
  Keep per-template ordered action contracts, explicit presence, sensed-only
  movement summaries and anonymous off-cell four-value scent. Late consequence
  adapters support all 14 learners: keep learned arrays private and evidence
  snapshots fixed. Train the final adjusted distribution/scores; synchronize Q
  target and GRPO reference adapters, sum QR quantile gradients, keep recurrent
  evidence outside cells and include TRPO adapters in its KL-constrained update.
  Reject actor/adapter updates together at applicable KL gates.
  Never move evidence into the physical trunk or drop dynamically masked action
  knowledge; preserve archived inference/gradients and lifecycle parameter blocks.
- Fresh configurations enable general species/action consequence inputs and
  persistent totals by default. Respect explicit global/per-brain opt-outs and
  explicit context/both/publication controls. Apply defaults only at fresh Python
  and native genesis, never raw validation or captured checkpoint restore/import.
  Legacy omissions retain old off/context semantics and old signatures; never
  silently pad weights. Fresh V7 consumers default to late_consequence {}; explicit
  consequence_integration input with no adapter retains early inputs. Captured
  adapter absence stays early on restore/chaining. Local witnessed observations
  and auxiliary heads remain opt-in. See [collective learning](docs/social-learning.md).
- Collective/consequence observations append after tracking/scent and
  enter model signatures. V7 consequence scopes context/species_action use four values per configured action;
  both concatenates general then context. Legacy canonical scopes use 48/96 values,
  while V6 expands memberships. Preserve independent confidence and
  no duplicate evidence collection. Keep same-species local visibility, hidden-outcome and
  reward boundaries explicit. Shared consequence counts are population-level
  training knowledge, not shared policy weights or biological remote sensing.
  Persist tables once, freeze updates outside training and isolate GRPO trial
  copies; see [collective learning](docs/social-learning.md).
- Optional persistent species/action totals must survive context LRU eviction and
  respect episode publication. Auxiliary outcome heads support PPO/masked PPO;
  train only on the owning animal's current rollout observations, zero consequence
  target inputs on the auxiliary branch, and honor the PPO KL gate. Do not pool
  foreign actor trajectories or share private head/optimizer arrays. Preserve
  head signature, champion weights, child inheritance/mutation and exact recovery.
- Optional `aging.combat` requires enabled aging and separately explicit combat
  maturity, never reproductive fallback. Apply juvenile growth times senescent
  decline at action-start age using the same private onset. The senescent floor
  is not a combined-factor floor. Scale each hunting contribution and contest
  winner damage; preserve capped/proportional harm, strength, effort, masks,
  observations and independent brains. Absent blocks preserve exact old damage;
  native capability 20 is required. See [age combat](docs/lifecycle.md#optional-age-scaled-hunting-and-contest-damage).
- Optional `competition.mode: preference` uses selected-action relative scores
  for exact-species shared cells/scarce resource food, with no aggression-only
  fights or challenge output. Preserve strict both-above-threshold gating,
  health/energy/habitat and one-fight eligibility, physical strength winners,
  safe affordable yielding, masks/late scores and actual GRPO trial memory.
  Keep brains independent and score state ephemeral; source/native capability
  19 is required. Scoring temperature must not alter action sampling. See
  [competition](docs/competition.md#optional-preference-based-contests).
- Optional neural V7/V8 `group_observation` supplies eight current visible
  same-species physical cues before local witnesses/evidence. Preserve visual,
  aquatic and stranded-ID restrictions, distance²/ID ordering and private brains.
  It uses existing actions without forced following or proximity reward. Absent
  options preserve old shapes; radius/count enter signatures and no automatic
  weight padding is allowed. GEP rejects this option. Native capability 18 is
  required; see [local association](docs/social-learning.md#optional-local-groups-and-learned-following).
- Optimize disk, RAM and repeated computation while preserving recorded values,
  playback controls, chart history, random seeking and legacy readers. Caches of
  dynamic observations must invalidate when relevant animals/resources change.
- Results, model libraries, caches and virtual environments stay ignored. Small,
  intentional documentation assets under `docs/assets/` are tracked. Keep work
  inside this checkout; do not commit source screen recordings or experiment data.
- Keep shared examples portable: use repo-relative paths or `/path/to/wtf`,
  without personal usernames or machine-specific home paths.

## Customization and extension contracts

Food-web/habitat changes must preserve directed edible and explicit-threat
configuration, per-food energy/gain-feedback values and learned action selection.
Use [food-web definitions](docs/food-web.md). V8 is opt-in: actor-relative resource,
edible-animal and threat groups plus four habitat cues before social/evidence;
V1–V7 captured behavior stays exact. Land/aquatic/flying rules share one occupancy
grid and walls, with habitat-aware capacity, founder/pair placement, mating routes,
birth cells and masks in Python/C++. Private progressive stranding counters
checkpoint once; species-static rules stay metadata. Mixed habitats need explicit
obstacles and do not combine with enclosure placement. Optional top-level
`aquatic_resources` owns water initial quantity/capacity/growth and algae/plant
appearance; `resources.aquatic_patch_count` remains a subset of the total patch
count. Absence keeps shared legacy budgets/glyphs. Persist static settings once
in config metadata; do not add repeated kind/config fields to dynamic frames.
Fresh aquatic species receive `habitat.vision` (land_radius 2, stranded_radius 2,
animal limit 1) without a legacy switch; fresh explicit vision objects also fill
missing land_radius. Any dry target has the land cap from either observer
surface; water-to-water sight keeps configured range. Dry observers also have
the stranded cap for all targets and a global nearest visible-ID budget across
species/roles (distance² then ID), with separate resource slots. Exact restore
preserves absent vision and older captured vision objects lacking land_radius. Apply it to mate/peer/GEP/tracking/social-neighbor inputs;
physical masks/mating geometry stay independent of generic target selection,
while the radius cap still applies. Preserve scales, widths, navigation danger,
scent and stranding harm. Captured omission stays normal; legacy true still
restricts all target cells to water, false stays normal. Reject both controls
together. Native capability 17 is required. Never turn threat lists or food preferences
into forced actions.


Use the [customization handbook](docs/customization.md),
[complete schema field definitions](docs/configuration-reference.md),
[species recipe](docs/species.md) and [policy checklist](docs/extending-policies.md)
when changing the setup. Every new schema property needs a meaningful description;
update Python validation and regenerate/check the field reference with
`python -m work.build_config_reference`. Existing algorithms/species are JSON
choices; new type identifiers need explicit dispatch, signatures, persistence,
birth/mutation, diagnostics/viewer semantics and test-fixture integration.
Use [world/action extensions](docs/extending-worlds-and-actions.md) for new map
mechanisms or action implementations; review masks, effort, native fallbacks,
observations, replay codecs and viewer semantics together.
There is no dynamic external-policy plugin registry unless one is implemented
and documented. Keep tutorial recipes clearly separate from installed support.

## General Experience Policy contracts

[GEP](docs/gep.md) is non-neural. Keep compact direct `gep_scene` widths and
ordered species names in signatures; count only currently visible animals and
allow overlapping food/threat/peer/mate/competition roles. Physical eligibility
remains exact and never becomes a forced learned action. Case matching uses
bounded per-action top-K and independent personal memory plus one shared bank per
species; exclude origins already represented privately to avoid double-counting.
The species bank intentionally contains aggregated reward-derived return facts,
not raw reward sequences, pending private windows or neural policy trajectories.
Reward horizons close samples, not memory lifetimes. Recency counts completed
case updates. When capacity can fit represented actions, protect each action's
last prototype before applying retention priority; insufficient budgets use global
priority rather than promise impossible coverage. Preserve significant negative outcomes as well as successes,
parent-case ages and bounded provenance. Champions carry private cases;
checkpoints carry shared banks once. Newborn pending state/RNGs reset and neural
weight mutation skips GEP evidence. Keep matching explanations and replay samples
compact; never invent neurons or infer a live species bank from a private archive.
GEP FP64 case statistics are distinct from neural FP32 model storage. Native
execution remains C++ only and requires capability 17.

## Distribution resources and platform checks

Preserve installation from a wheel/sdist outside this checkout. Runtime assets
are allowlisted in `packaging_assets.json` and located by `resources.py`; new
shipped presets, maps and viewer modules must enter that list. Read-only package
assets and writable current-directory/explicit result/library paths are separate.
Do not import training eagerly from the package root just to expose public names.
Check installed commands, viewer HTTP assets, map presets, replay and checkpoint
restore using `work/check_installation.py` in an isolated venv/working directory.
Pure Python is the portable default; native builds are opt-in and must never reuse
a host `.so`/`.pyd`. Ubuntu CI configuration is not evidence of an executed pass.
Do not publish or run containers unless authorized.

## Documentation boundaries

Maintain [the biological evidence registry](docs/biological-evidence.md) when biological
or behavioral rules change. Separate primary-paper support, explicit implementation
approximations and simulation efficacy; record taxa/access limits and do not imply
that uncalibrated constants, neural inheritance or global knowledge are proven biology.

Keep package Markdown focused on current mechanics, interfaces, configuration,
architecture and reusable workflows. Do not add individual run names/IDs,
observation tables, campaign progress or trial histories to general guides.
Implementation and regression/benchmark evidence may explain adopted improvements.

The local, Git-ignored paper workspace under `docs/paper/` may retain observation
history and supporting evidence. It is separate from package documentation; do not link
ordinary operational guides to studies unless that connection is necessary.
Store other experiment reports in ignored results or caches by default.

`docs/calibration.md` is the living exception for recommendations: after relevant
evaluation, update the current best-supported settings, objective, applicable
conditions and tradeoffs when warranted. Keep it a current decision reference,
not an experiment log; inconclusive trials do not require another entry.

Running/analyzing an experiment or adding paper observations is not a software
release and must not create/extend a rollout record. Release notes cover actual
implementation, interface or adopted configuration changes and their validation.
Keep existing version/commit history accurate without recording experiment outcomes.

The [documentation hub](docs/index.md) and `zensical.toml` organize the public
GitHub Pages site. Reuse maintained guides; do not duplicate installation or
example content for the website. Keep the publication filter in `work/docs_site.py`
and site/navigation checks current. Never publish ignored paper, experiments or
results through documentation builds. See [website upkeep](docs/documentation-site.md).
Documentation-only site changes need no release record unless explicitly requested.
The [source call/caller reference](docs/source-graphs.md) is generated with Doxygen
and Graphviz through `work.build_source_docs`, then copied by the site wrapper.
Keep generated HTML/SVG/XML and source inventories under ignored caches; do not
hand-edit generated graphs or treat static relationships as exhaustive runtime calls.

## Documentation visuals

Use visuals selectively when they make structure, ownership, spatial relations
or state transitions quicker to understand. Prefer connected/nested blocks for
containers, records, arrays and references; use diagrams to explain relationships,
with values as supporting examples. Do not add a figure to every guide or turn
prose into boxes. Keep tables for comparisons/field lists and prose or commands
for straightforward instructions. Reuse/link existing figures before duplicating
them. See [visual documentation guidance](docs/visual-guide.md#when-a-visual-helps).

## Working and checking

Use Python 3.12+ (`python3.12 -m venv .venv`); native kernels are validated
on CPython 3.12–3.13. Use `.venv/bin/python` and install runtime dependencies only in `.venv`.
`requirements.txt` currently contains tqdm; learning code has no ML-framework
dependency. Preserve progress reporting during training. Prefer code inspection
for optimization requests; do not start profiling or expensive training without
scope that calls for it.

### Mandatory formatting after development updates

After every code-changing development update, run the formatters over **all
project source files**, including tracked files and new non-ignored source files,
even when only one file changed. Format before final validation and before
reporting the update complete. Follow [the formatting workflow](docs/development.md#mandatory-formatting).

- Python: Black, including simulation, tests and `work/` tools.
- C/C++ and CPython extensions: clang-format, including native headers.
- JavaScript (`.js`, `.mjs`, `.cjs`), CSS, HTML and maintained JSON: Prettier.
- Shell scripts: shfmt, preserving each script's shell dialect.

Exclude virtual environments, dependencies, results, checkpoints/model archives,
build products, caches and generated documentation/media. Preserve existing
formatter configuration; formatting must not change program behavior or rewrite
generated assets. Keep formatter dependencies isolated in the project's dev
environment. If a formatter is unavailable or fails, resolve it when authorized
or report the exact blocker; never silently skip a language or claim success.
Run the corresponding check modes after formatting; if validation needs another
code edit, repeat formatting and the relevant checks. Include formatting status
in the final handoff. Documentation-only edits use documentation validation.

Inspect `git status` before editing and preserve existing work. Select relevant
checks from [development](docs/development.md). The standard suites are:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -v
node --test tests/*.test.mjs
```

Use temporary/ignored outputs for verification. A documentation-only change needs
link/asset/skill checks rather than a training run. Restart a playback server after
Python reader/server changes; it can otherwise serve new JS with old readers.
Stop only a process you started or that the user asked you to stop.

For an adopted implementation/configuration rollout, update the relevant guide
and [release hub](docs/releases/README.md). Versions have four components. Mark uncommitted work Pending; record
only real commit hashes. Do not create commits, tags or package-version changes
just to maintain release docs.

## Repo-local skills

These reusable workflows live in `.agents/skills/`:

- [wtf-analyze-run](.agents/skills/wtf-analyze-run/SKILL.md): saved experiment analysis.
- [wtf-optimize](.agents/skills/wtf-optimize/SKILL.md): simulation/storage optimization.
- [wtf-release-docs](.agents/skills/wtf-release-docs/SKILL.md): rollout records and links.
- [wtf-reviewer](.agents/skills/wtf-reviewer/SKILL.md): independent commit/PR review and verified fixes.
- [wtf-doc-sync](.agents/skills/wtf-doc-sync/SKILL.md): code-to-documentation synchronization before commit review.

Read a skill when its workflow matches the task. It supplements the guides;
it does not authorize new experiments, data conversion or publishing.

Before code changes enter commit review, hand the stable diff to a separate
`wtf-doc-sync` agent. It synchronizes affected guides/examples/visuals, checks
current-source versus published/legacy contracts and validates documentation
navigation/builds. Give its completed handoff to the reviewer. Reuse an already
completed sync for an unchanged diff; reviewer fixes that alter public behavior
require a focused follow-up sync. No permanent process or Git hook is installed.
If separate execution is unavailable, disclose a self-sync and its limits.

For substantial changes or explicit commit/PR reviews, apply `wtf-reviewer` in a
separate reviewer context after handing off a stable diff and its behavioral
contracts. Coordinate file ownership before fixes and repository-wide formatting.
Use a scoped review per handoff, without a permanent agent or background watcher.
If separate execution is unavailable, identify the pass as self-review.

Reviewer passes run Pylint on reviewed Python sources, including staged and new
files. Use specific, narrowly scoped `# pylint: disable=message-name` comments
with adjacent reasons for justified exceptions; never blanket-disable warnings
to hide defects. See [Pylint review](docs/development.md#pylint-review).

Before review handoff, run `.venv/bin/python -m work.check_ci` using the pinned
`requirements-ci.txt` tools: Black, full maintained-source Pylint checks, portable
wheel/sdist build and strict metadata validation. Review full Pylint output on
changed Python files as well. Run relevant documentation/native/installation
checks from the workflows and distinguish local results from unrun CI matrices.

Ready-mate targeting reuses existing slots; preserve explicit nearest/zero approach
feedback and captured legacy omission. Private mate-progress credit belongs only
to checkpoint world state, not animal replay records or shared brain arrays.
Maintain Python/native parity and a lifetime credit cap across target changes;
never bypass proximal mating radius or mutual consent. See docs/lifecycle.md.

Bounded pursuit and per-cycle mating credit have been removed. Reject retired
settings/checkpoint ledgers explicitly; retain historical replay event accounting,
lifetime mating credit and auxiliary/late consequence mechanisms. Native lifecycle
capability version 11 is required to avoid executing stale reward, mating-visibility or consent-aware approach implementations.

Maintain docs/biological-feature-decisions.md when biological additions or
biology-inspired learning aids have negative, mixed or insufficient evaluation.
This designated register may retain concise aggregate evidence and scope for
feature decisions; raw experiment histories/run identifiers stay in ignored
results. Distinguish failed variants, limited benefits and untested mechanisms.
Do not promote an unsuccessful control or remove core biology solely to improve
population counts. Reopen deprioritized ideas only with new evidence/hypotheses;
retirement is a separate compatibility-preserving implementation change. The
register must separate removal candidates, useful optional features, cases
needing evidence and completed removals. Do not preserve every unsuccessful
handling indefinitely as a disabled runtime branch; define its deletion scope
and artifact compatibility plan when removal is the recommendation.


Maintain [the project-wide experimentation register](docs/experimentation.md) for
substantive biological, learner, performance, storage, viewer and restructuring
experiments. This designated exception may retain concise aggregate outcomes,
controls, scope and adoption decisions; raw histories and run identifiers stay
ignored. Distinguish correctness, measured benefit, modeling choice and published
availability. Keep stable family entries and the recorded-rollout coverage current;
include failed/unpromoted prototypes and superseded approaches without inventing
missing evidence. Link biological retirement details rather than duplicating them.
Update calibration and common presets only when warranted. An experiment alone
is not a release, and removal candidates are not completed removals.
