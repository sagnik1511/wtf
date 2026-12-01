# Development and verification

[Project overview](../README.md) · [Architecture](architecture.md) · [Performance](performance.md)

Commands in this guide run from the project root using Python 3.12+. Create the
development environment with `python3.12 -m venv .venv` and install
`requirements.txt` there. To upgrade an existing environment, stop its processes
when convenient, rename it to `.venv-py39-backup` (or another ignored backup),
then recreate **at `.venv`** and reinstall dependencies and formatter/build tools.
Do not move a newly built venv into place: console-script shebangs embed its
creation path. Rebuild optional native kernels with the new interpreter. Restore
the backup to its original path if rolling back, together with compatible source.

For a new coding session, start with [AGENTS.md](../AGENTS.md) and the maintained
[project context](project-context.md). Repo-local workflows live under
[`.agents/skills/`](../.agents/skills/); their entrypoints are linked in AGENTS.md.
Read the matching skill for saved-run analysis, optimization or release work.
These files are tracked so future sessions can recover project decisions without
relying on chat history. They add no runtime dependencies.

```sh
.venv/bin/python -m unittest discover -v
# Optional JS playback-engine checks (requires Node.js 20+):
node --test tests/*.test.mjs
```

Tests cover strict configuration validation, resource limits, blocked and contested movement, feeding rewards, simultaneous hunts, starvation, occlusion, independent weights, positive-feedback learning, terminal versus truncated experience, evaluation behavior, deterministic and randomized runs, exact JSON checkpoint continuation including future random seeds and mixed PPO/Q models, PPO finite-difference gradient checks and terminal/truncated rollouts, resets, streamed recording correctness, recording transparency, committed-chunk visibility, bounded playback chunk loading, seeking, and read-only HTTP endpoints.


## Mandatory formatting

Every code-changing development update ends with repository-wide source
formatting, followed by formatter check modes and the checks relevant to the
change. This is required for developer agents by [AGENTS.md](../AGENTS.md#mandatory-formatting-after-development-updates).
Format all maintained source files, including new non-ignored files, rather than
only the files changed in that update.

| Source | Formatter | Verification |
| --- | --- | --- |
| Python in `wtf/`, `tests/`, `work/` | Black | `black --check` on the same source set |
| C/C++ and CPython extension source/headers | clang-format | `clang-format --dry-run --Werror` on the same source set |
| JavaScript, CSS, HTML and maintained JSON | Prettier | `prettier --check` on the same source set |
| Shell scripts | shfmt | `shfmt -i 2 -d` on the same source set |

Use the repository's existing formatter settings, with dependencies isolated in
`.venv` or the project's local development-tool environment. Python formatter
invocations should use `.venv/bin/python -m black` once installed there. Do not
silently fetch or run an unpinned tool through a package-runner command. If a
required tool is unavailable or fails, resolve the dependency within authorized
scope or report which formatter prevented completion.

The repository keeps native indentation in [`.clang-format`](../.clang-format)
and JavaScript quote style in [`.prettierrc.json`](../.prettierrc.json). Shell
formatting uses two-space indentation (`shfmt -i 2`) and the script's own dialect.
The 0.0.1.14 formatting pass used Black 24.10.0, clang-format 22.1.5,
Prettier 3.3.3 and shfmt v3.11.0 (`shfmt-py` 3.11.0.2). Local tool setup:

```sh
.venv/bin/python -m pip install black==24.10.0 shfmt-py==3.11.0.2
npm install --prefix .cache/formatters --cache .cache/npm --no-audit --no-fund --save-exact prettier@3.3.3
```

Black and shfmt run from `.venv`; Prettier runs from
`.cache/formatters/node_modules/.bin/prettier`. The native formatter uses the
installed `clang-format` executable. These development tools and their caches
are isolated from runtime dependencies and remain ignored by Git.

Build the file set from Git-tracked files plus new non-ignored source files.
Exclude `.venv`, `node_modules`, results, brain libraries/checkpoints, native build
outputs, caches, generated documentation assets and media. Format native headers
as well as implementation files, and preserve shell dialects. Formatting source
strings must preserve behavior; generated SVG/HTML exports are regenerated with
their own tools only when their source or output actually changes.

Run relevant tests after formatting. If a fix changes code again, repeat the
format/check cycle. Summarize formatter results in the final handoff, including
any unavailable tools. Documentation-only updates require link/asset checks;
they do not trigger an unrelated source-wide reformat or training run.

## Documentation sync before commit review

After code stabilizes, the developer delegates one scoped pass to a separate
[wtf-doc-sync agent](../.agents/skills/wtf-doc-sync/SKILL.md), then sends its handoff
to the reviewer. The agent checks affected guides, configuration/API examples,
compatibility, diagrams and navigation against actual code. It fixes documentation
and runs site checks without modifying simulation behavior or committing work.
A repository-wide audit is used when explicitly requested; routine changes follow
their affected documentation paths.

```text
Use $wtf-doc-sync in a separate agent to synchronize documentation with this
stable working-tree diff before commit review. Validate affected guides,
examples, diagrams and navigation; report unresolved code/document conflicts.
```

The handoff records scope, corrected mismatches, checks and remaining blockers.
If review changes a public contract, request a focused follow-up sync for that
delta. This is an agent workflow, not an installed Git hook or background watcher.
A missing/blocked pass is reported explicitly, and a self-sync is identified when
separate execution is unavailable. See [site validation](documentation-site.md).

## Independent review handoff

Keep the reusable [wtf-reviewer skill](../.agents/skills/wtf-reviewer/SKILL.md) in
`.agents/skills/wtf-reviewer/`.
For substantial changes or explicit commit/PR reviews, the developer hands a
stable commit/range or working-tree diff to a separate reviewer context, along
with the relevant behavior and compatibility contracts. The reviewer inspects
callers and edge cases, verifies findings, and coordinates fixes with the
developer. Pause overlapping edits before handoff and global formatting.

Example requests:

```text
Use $wtf-reviewer in a separate reviewer context to review commit <sha>.
Verify findings, fix clear defects and report ambiguous behavior decisions.

Use $wtf-reviewer to review this stable working-tree diff against HEAD.
Keep simulation and viewer behavior unchanged except for the requested feature.
```

A parent developer delegates one review; the reviewer does not recursively
spawn reviewers. This uses an on-demand context rather than a persistent agent,
Git hook or background watcher. If separate execution is unavailable, report
self-review explicitly. Reports belong in chat or ignored `.cache/reviews/`. For release reviews, the
reviewer also fills the release template's **Fixes and optimizations** section
with verified change summaries and remaining decisions. Package guides do not
collect review transcripts. External PR comments,
commits, pushes and publication still require explicit authorization.

The shared quality helper makes local checks reproducible:

```sh
.venv/bin/python -m work.check_quality --fix
# Read-only checks, or inspect the maintained source inventory:
.venv/bin/python -m work.check_quality --check
.venv/bin/python -m work.check_quality --list
```

`--fix` formats all maintained sources and then runs formatter check modes,
Python/JavaScript syntax checks, JSON/TOML parsing and `git diff --check`.
Logs go under ignored `.cache/quality/`. Missing tools cause failure rather than
silent installation or skipped languages. Tests and any configured semantic
linters remain separate: syntax/format checks cannot establish correctness.
Generated exports use their producer's checks; maintained asset CSS is source.

### Python CI and build preflight

The package workflow runs two required Python quality jobs on Python 3.12 and
Ubuntu 24.04 before the portable/native build matrices. Black checks every
maintained Python source, including tests and tooling. Pylint checks that same
inventory with its full default diagnostics, rather than an error-only package
profile. Missing or deleted/generated files are excluded by the shared inventory.
Specific, reasoned exceptions live beside the affected functions/classes or
self-contained regression modules; there is no global warning-disable
configuration, baseline allowance or permissive score threshold.

Install the same pinned tools and run the local preflight before handoff:

```sh
.venv/bin/python -m pip install -r requirements.txt -r requirements-ci.txt
.venv/bin/python -m work.check_ci
# Or select a gate while fixing a failure:
.venv/bin/python -m work.check_ci --black
.venv/bin/python -m work.check_ci --pylint
.venv/bin/python -m work.check_ci --build
```

`requirements-ci.txt` includes setuptools explicitly because maintained native
build scripts import it, while Python 3.12+ virtual environments do not seed it.
A build backend installed in a temporary isolated build environment does not
satisfy imports in the separate Pylint environment. Reproduce CI with a fresh
venv and a tracked-source checkout without local native binaries when changing
the quality gate; an established development venv can hide missing dependencies.

The build gate creates an isolated build environment, builds both the source
archive and a portable wheel from it, and runs `twine check --strict` on exactly
those new artifacts. A temporary directory under ignored `.cache/ci-builds/`
is removed afterward; stale distributions are neither validated nor deleted.
It does not publish or replace experiment data. Optional native settings in the
calling shell cannot turn this portable preflight into a native build. The
existing CI installation/native matrices still validate installed commands,
viewer assets and checkpoint recovery independently.

`wtf-reviewer` runs this preflight plus the checks relevant to the changed
contracts: documentation builds/links, native builds and isolated installation
checks when applicable. Report unavailable dependencies or matrix cases explicitly.
Local success is not evidence of an executed Ubuntu GitHub Actions pass.

### Pylint review

`wtf-reviewer` runs Pylint separately from formatters and syntax checks on Python
files in the reviewed commit/range or working-tree diff, including staged and
new untracked sources. Deleted and generated files are excluded. Use the review
base rather than just `git diff` without a base; a staged file must not escape
review. With no Python changes, record the check as not applicable.

Install Pylint into the project development environment, then run it on the
reviewed files using existing repo configuration if present:

```sh
.venv/bin/python -m pip install -r requirements-ci.txt
.venv/bin/python -m pylint --persistent=n --reports=n path/to/changed_file.py
```

Pylint is not a runtime dependency. The quality helper does not run it implicitly.
Fix meaningful findings. For a false positive or a refactor with no useful
benefit, add a specific, narrowly scoped suppression and an adjacent reason:

```python
# One explicit physical phase keeps the established update order easy to audit.
# pylint: disable-next=too-many-locals
```

The comment belongs immediately before the affected definition/statement.
Inline `# pylint: disable=message-name` is also valid. Use disable/enable around
larger blocks only when necessary; avoid blanket `disable=all` or global warning
suppression. Investigate correctness warnings before considering suppression.
Report inherited/out-of-scope findings separately instead of hiding them. Rerun
Pylint and include its version, file scope, exit status and deliberate suppressions
in the review handoff. Missing Pylint or nonzero exit status is not a passing lint
check; an unresolved behavior decision stays visible for the owner.

Run all maintained-source formatters after the cleanup, then rerun full Pylint;
Black may move multiline expressions away from line-specific directives. Attach
exceptions to their actual owning scope or expression and verify their effect.
An optional `--enable=useless-suppression` audit can identify stale directives;
inspect platform-dependent imports and native inference before removing one.
Preserve semantic distinctions such as exact numeric type checks and duplicate-key
rejection in `dict(..., **data)` rather than applying a linter rewrite blindly.

## Documentation website

Use the [website maintenance guide](documentation-site.md) for GitHub Pages,
local preview, navigation and publication boundaries. The [documentation hub](index.md)
is the starting point for readers. Documentation deployment does not require a
software release.

## Documentation visuals

Apply the [selective visual guidance](visual-guide.md#when-a-visual-helps): diagrams
should reveal useful structure or relationships. A clear table, short paragraph
or command often needs no figure. Prefer existing visual cross-links and verify
new structural examples against the implementation.

## Choose checks for the change

Use the focused checks described below. Documentation/media work does not require a new ecology training experiment.

![Choose checks for the change](assets/diagrams/choose-checks-for-the-change.svg)

The viewer suite includes `tests/theme-contrast.test.mjs`: it checks semantic
CSS text/background pairs in both palettes and executes the canvas birth/death
renderers to verify their badge contrast. When changing labels, also inspect
normal, disabled, loading, empty, error and event states in both themes. Check
selected-animal diagrams and dialogs; numeric contrast tests do not detect
clipping or excess layout text.

## Local server

The server binds only to `127.0.0.1`. Use `--port 8001` if the default port is occupied. Close the terminal process or press Ctrl-C to stop it.

## Working conventions

Keep Python packages inside `.venv`. Simulation changes should be checked with
seeded runs and exact checkpoint continuation where relevant. Performance tests
compare observations and numerical operations against reference implementations;
timing thresholds are kept out of unit tests.

Generated `results/`, `brain_library/`, `.cache/`, bytecode and `.venv/` are
ignored. Benchmark output and local reference snapshots under `work/performance/`
are ignored; runnable benchmark scripts are retained. Champion publication is
disabled in CLI unit-test subprocesses with `--no-library`, while dedicated
library tests use temporary directories.

Tests also cover model compatibility, independent warm-started agents, ancestry,
pre-death model capture, missing-library checkpoint restores, analyzer coverage,
energy budgets and inherited learning-counter baselines.

## Release records

Keep [the rollout hub](releases/README.md) and its versioned child documents
current when preparing implementation changes. Use the [release template](releases/TEMPLATE.md),
record actual commit hashes only after they exist, and distinguish Pending work
from Committed history. Include behavior, compatibility/migration, validation
results and rollback considerations. Documentation-only hash reconciliation stays
attached to the rollout it records. Do not change the Python package version or
create Git tags merely to update this documentation index.

## Advanced algorithm checks

`tests/test_advanced_algorithms.py` checks GRU gradients through two timesteps,
quantile Huber and masked-policy derivatives, actor/critic information separation,
current/next critic contexts, terminal/truncated bootstrap, newborn memory,
mask preservation, bounded replay, mixed policies, GRPO trial isolation,
recording transparency, frozen evaluation weights, exact JSON/compact resume,
and CLI progress/archive/warm-start workflows. See the
[advanced algorithms guide](advanced-algorithms.md) for the experiment semantics.

Reproduction-window tests additionally cover inclusive bounds, per-animal spread,
positive-step clipping, one draw per clock, all delayed-birth gates, cooldowns
measured from actual births, legacy zero-deviation RNG behavior and pending-clock
preservation across JSON/compact checkpoints and delta replays.

`tests/test_advanced_efficiency.py` guards against duplicate GRU head passes,
unused bootstrap/target outputs, repeated QR-DQN diagnostic inference, duplicate
MAPPO contexts, critic inference during greedy MAPPO execution, discarded default
networks and per-agent trial occupancy/controller copies. These checks count
operations and validate numerical results, without timing thresholds or profiling.

`tests/test_binary_storage.py` verifies typed-column Python/JavaScript parity,
signed zero and large seeds, corruption rejection, playback seeking, binary
checkpoint continuation for all algorithms, recording transparency, atomic
verified conversion, legacy HTTP fallback and bounded/invalidation-safe telemetry
caching. [Binary storage](binary-storage.md) documents formats and migration.

`tests/test_dataflow_reuse.py` checks shared movement/event-count decode reuse,
detached responses, earlier-chunk/manifest edits and deletion, fixed-size source
identities, entry/payload bounds and oversized-grid bypass. Its native case
compares complete Python/native weights, biases, optimizer and RNG state for a
128-sample masked-PPO rollout that exceeds evidence-staging admission. The
existing augmented-PPO suite covers admitted small rollouts, auxiliary updates,
centralized contexts and KL rejection; GRPO trial tests retain isolated RNG,
world, birth and recurrent-memory checks, including cached Gaussian RNG state.
Native numeric/key tests cover transient lookup keys and owned long Unicode
insertion keys. Deletion owns its key throughout compaction, including a key
borrowed from the same object's fields. On Linux/macOS, the optional-native
suite compiles an AddressSanitizer regression for that aliasing case when a C++
compiler is available. This distinguishes cheap borrowed lookups from the
required ownership of inserted/deleted keys. Use
`python -m work.benchmark_dataflow --help` for paired process time/RSS probes;
its method regression distinguishes legacy `q_network` templates from actual
scalar `dqn` templates and verifies the configured algorithm names. An isolated
worker regression launches outside the checkout with Python's isolated import
mode and verifies source resolution and the reported algorithm map. Timing
thresholds are not unit-test assertions.

`tests/test_native_inference.py` compiles a standalone C++ probe that compares
rolling-buffer full/ranged dense predictions bit for bit with the retained
backpropagation tape. It checks invalid widths/ranges, signed zero, checkpoint
immutability and requested allocation counts. Inference-only callers may omit
tapes; gradient calculation and requested activation diagnostics must keep
them. Allocation counts in this probe are not process-RAM measurements.
Habitat founder regressions compare complete seeded worlds with the reference
placement order. A local counter may replace repeated free-pool scans only
while removals remain the pool's sole mutation; preserve dry/wet reservations
and every RNG draw. The paired data-flow runner includes both Python and native
founder-only construction separately from complete coastal training loops.
Benchmark workers also report engine/arithmetic/codec backend identities. Reject
unmatched backends before accepting timings: a copied source tree without its
optional extension can otherwise turn a code comparison into a native-versus-
fallback comparison. Rebuild both source snapshots and preserve the unchanged
server case as a control.

`tests/test_simulation_caches.py` verifies the bounded per-world visibility LRU,
obstacle/implementation invalidation, checkpoint exclusion, current target
selection, reproduction timing flag reuse, one-pass populations and final-only
champion model copies against the former ranking path. Cache checks use call
counts and exact state comparisons rather than wall-clock thresholds.

`tests/test_mutation.py` covers sparse matrix-only changes for all algorithms,
parent/RNG independence, zero/disabled behavior, optimizer/target/reference
resets, update accounting, lineage inheritance, frozen evaluation, GRPO trial
isolation, readable mutation metrics, champion provenance and exact JSON/binary
resume. Forced events also pass the JavaScript binary replay decoder.

`tests/test_paired_reproduction.py` covers sex-specific founder templates,
independent uniform crossover and fresh child training state for all nine
algorithms, both-parent lineage through JSON/binary checkpoints, pair population
caps, single-survivor infertility, legacy migration and dual-parent energy
accounting. Reproduction/window fixtures now require eligible pairs; JavaScript
birth-marker checks retain both parents across chunk transitions.

`tests/test_sex_champions.py` covers four independent champion groups, sex-specific
archive paths/ancestry, all-supported-algorithm warm starts and chaining, broad/narrow
CLI precedence, fresh/missing-sex behavior, incompatible sex rejection, shared
library filtering, version-1 migration and source-independent checkpoint resume.

`tests/test_multiple_species.py` checks arbitrary species names with two prey
and two predator species, independent controllers, all-algorithm checkpoint
resume, diet-based perception/masks/combat, same-species pairing, eight champion
groups, generic CLI/CSV output and binary replay/telemetry/analysis. Tests use
local fixtures; shipped presets keep exactly one species per role.
`tests/species-style.test.mjs` checks generated and explicitly configured colors
without fixed-name or fixed-palette assumptions.

`tests/test_geography.py` covers swim/health/energy/depth gates, fractional and
negative river vectors, intermediate-cell collision/corner handling, slope costs,
drowning attribution, terrain mating isolation, all-supported-algorithm 32-input
training and exact JSON/binary resume, mutations, GRPO static-map isolation,
embedded map restoration, CSV/CLI output and Python/JS binary replay parity.
`tests/terrain.test.mjs` covers static map rendering, metadata across seeks/runs,
new dashboard fields and final death/kill positions after drift.

## Terrain calibration experiments

[Calibration](calibration.md) documents optional, explicitly requested training
comparisons. `python -m work.calibrate_terrain` uses tqdm and writes only scalar
results/configurations under ignored results. It is an experiment utility, not
a default verification step. Its defaults run 45 short episodes; select fewer
seeds/maps/variants when a small smoke check is sufficient.


## Optional native kernels

Build with `.venv/bin/python -m work.build_native` on a supported interpreter.
`tests/test_native_kernels.py` checks strict dense/output-range/backprop agreement,
all-supported-algorithm checkpoint/backend switching, nonzero Adam momentum/clipping,
legacy fallback, malformed buffers/dimensions and missing-extension behavior.
Run the full suite with both `WTF_KERNELS=native` and `WTF_KERNELS=python` after
changes. Native-specific checks skip when no supported extension is built. See
[CPU kernels](native-kernels.md) for build requirements and reproducible benchmarks.


The second rollout adds `tests/test_native_extensions.py` for exact fused PPO,
GRU, quantile, group, codec and lifecycle behavior, malformed inputs and API-version
fallback. See [the v2 report](native-kernels-v2.md) for native-to-native benchmark
commands, replay-byte checks and the saved 1,500-step comparison. The data-path
probe is `work/performance/benchmark_data_kernels.py`.

`tests/test_champion_promotion.py` covers strict and tied records, independent
species/sex pools, warm-start baselines, opt-out/legacy resume, source removal,
all-algorithm binary checkpoint continuation, unchanged archive identities,
weight deduplication, signed zero/legacy FP64 and invalid/corrupt references.
Legacy per-episode ancestry tests explicitly opt out of strict retention.

`tests/test_early_stopping.py` covers patience boundaries, rank ties/regressions,
any-group resets, species and sex-specific criteria, warm-start baselines,
disabled/non-training modes, validation, exact binary continuation for all nine
algorithms, unchanged choices before stopping, CLI final artifacts, periodic and
completed-stop resume, and rejection of CLI resume overrides.

`tests/inspector-stats.test.mjs` verifies input offsets for observation versions
1/2/3 and k=1/4/16, presence padding, signed Q/probability scales, masks,
seek-safe bounded score-only histories and static sight-cache invalidation.
It compares overlay visibility against Python World rays on 48 cases spanning
eight presets and both diets. `tests/inspector-view.test.mjs` checks SVG rendering,
missing/legacy inputs, mating/terrain sections and disclosure persistence.

`tests/test_export_efficiency.py` counts configuration serializations during an
archive export, checks exact saved config/model values and verifies cache release
between exports. Inspector tests additionally cover deferred history creation,
one score pass per chart build, reopen reuse and score-only sample validation.
These checks use operation counts rather than timing thresholds.

## Generated files and Git hygiene

The root [ignore rules](../.gitignore) keep local results, brain libraries,
virtual environments, tool caches, native builds, coverage, dependency installs,
logs and temporary files out of new commits. Raw study work under
`docs/experiments/` is local output, including the uncompressed matrix tables.
The entire local manuscript workspace, `docs/paper/`, is ignored, including
sources and evidence. It is optional and is not available in a fresh clone.
Source code, environment/map JSON, repo-local skills, intentional diagrams and
documentation GIFs remain trackable. Do not add package-documentation links that
require files from the ignored manuscript workspace.

Check tracked files that already match ignore rules with:

```sh
git ls-files -ci --exclude-standard
```

Adding an ignore rule does not remove an already tracked file. After confirming
that a particular file is generated, `git rm --cached -- path/to/file` removes it
from the index while keeping the local copy. Avoid broad directory removal when
it contains maintained source, paper evidence or pending work. Ignoring outputs
does not delete them locally or reduce existing Git history.

## Documentation scope

Keep operational guides about current supported behavior and reusable procedures.
Use placeholder recording names in examples. Tests may substantiate an adopted
fix or optimization; individual ecological trials and campaign logs are not
package documentation or software releases. Paper observations stay in the
separate manuscript workspace without making operational guides depend on them.

After relevant evaluation, maintain `docs/calibration.md` as the current
best-supported recommendation, including objective, applicable conditions and
remaining tradeoffs. Replace superseded recommendations instead of appending
trial reports. Do not create or extend release notes solely because an
experiment ran or its observations were analyzed.

## Shared tools versus local research

Keep `work/build_*`, the documented calibration utility, documentation/media
regeneration tools and the maintained performance benchmarks available in Git.
They support package development, verification and public documentation assets.
Runtime tests, environment/map presets and repo-local skills remain maintained
source, even when the runtime can execute without them.

Paper runners, matrix campaigns, exploratory lineage/inheritance/density studies
and their experiment-only tests stay local under the explicit ignore rules.
Keep their import dependencies together locally; a fresh clone must not require
them to import the package or collect the maintained test suite. Source recordings,
learned models and generated measurements are also local. A study-only pending
note is not a package rollout. Intentional documentation GIFs, the banner and
reusable diagram sources/exports remain shared assets.

`tests/test_mating_context_efficiency.py` verifies phase-local mating reuse and
short-circuit birth-space checks. It checks fresh standalone behavior after
same-tick edits, independent restored contexts, unchanged RNG/checkpoint state,
ordered birth choices across terrain and the distinction between visibility
features and reproduction masks. Final birth eligibility must always be checked
after costs/combat rather than inherited from a decision-phase context.

`tests/test_founder_reporting_efficiency.py` guards founder-template construction
and model-load counts, original seeded state across all fourteen controllers, and
independent weights/configuration/RNGs. It also checks shared report scan counts
through the CLI, detached summary/snapshot maps, unsampled captures and fresh
standalone reads after same-tick edits. Keep report reuse explicit and confined
to the unchanged completed state; never infer freshness from tick alone.

`tests/test_explainability.py` compares archived inference and analytic local
gradients across all fourteen learners, verifies deep/top-k contracts, blob-cache
freshness/deduplication, inline compatibility, path bounds and the read-only HTTP
endpoint. `tests/explainability-view.test.mjs` checks signed charts, explicit
selected-animal requests, missing-model behavior, stale-response rejection and
release on close. Keep archived predictions distinct from recorded animal scores;
never label zero-state GRU analysis as historical recurrent inference.

The same Python suite checks grouped-input validation, revision-pinned requests
and bounded lightweight champion-header reuse for both pooled and legacy inline
archives. It compares cached versus forced-fresh responses, including header/blob
changes, model eviction, source-metadata mutation, deletion and oversized-header
admission. `tests/brain-playground.test.mjs` covers exact draft values, stale
responses, missing metadata, Reset, local-preview updates and first-open-only
consequence diagram construction/reuse. Playback remains a separate read-only
flow; these checks do not require a training campaign.

`tests/test_activation_diagnostics.py` checks all fourteen learners for unchanged
controller/world checkpoints and existing prediction fields with recording on
and off, one diagnostic inference pass, actual recurrent memory, detached FP32
visualization-only arrays, diagnostic scheduling and option validation.
`tests/brain-activations.test.mjs` checks selected-only display, chart reuse between
samples, backward/run/chunk transitions, death/close clearing and older-recording
fallback without archive/API requests.

Saved-brain follow-mode regressions in `tests/explainability-view.test.mjs` also
cover sample-level request deduplication, one in-flight/latest-pending queue,
stale selection/death results, pin/resume and bounded error retries.
`tests/api.test.mjs` checks the actionable restart message for old servers missing
the explanation endpoint. Archive-read tests fingerprint all fixture files before
and after analysis to verify that following cannot grow saved artifacts.

`tests/network-structure.test.mjs` checks depth-based rank (default k=2), full
unit counts, bundled dense connectivity, deep summaries, recurrent blocks and
legacy gray-unit topology. Brain-view tests verify lazy Advanced sections,
input/output priority and threshold redraws without explanation requests. Rank
is a viewer-only depth limit, separate from observation top-k or matrix rank.

## Source call and caller graphs

The [source reference guide](source-graphs.md) covers Doxygen/Graphviz setup,
per-component navigation and static-analysis limits. Run
`python -m work.build_source_docs` to regenerate its ignored output; the website
build publishes the source browser alongside the guides.
