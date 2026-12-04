# Native execution and Python queries

[Running experiments](running.md) · [Python tutorials](tutorial.md) · [Native numerical kernels](native-kernels.md)

The experimental, opt-in C++ engine owns world construction, physical stepping,
observations, fourteen neural CPU learners plus non-neural [GEP](gep.md), private
RNGs and episode lifecycle.
One Python call can execute many complete steps without Python callbacks per
animal or step. Founder initialization and between-episode champion chaining
also run natively. The ordinary `Experiment` API remains the portable reference;
C++ is selected explicitly with `--engine cpp`.

This describes the optional native engine included as source in package
0.1.0.16. The portable wheel remains compiler-free Python. Local regression,
installed-package, independent-review and workflow benchmark results are recorded
in the [release notes](releases/0.1.0.0.md) and [performance guide](performance.md#native-ppo-episode-engine).
All built-in learners have differential correctness coverage; timing/RAM figures
apply to the listed workloads.

The checkout includes the committed [0.1.0.1 lifecycle changes](releases/0.1.0.1.md)
and [0.1.0.3 mutual mating sight](releases/0.1.0.3.md) plus
[0.1.0.4 optional mate seeking](releases/0.1.0.4.md) and
[0.1.0.5 fresh general consequences](releases/0.1.0.5.md).
The current checkout additionally supports [optional local group inputs](social-learning.md#optional-local-groups-and-learned-following),
[preference-based competition](competition.md#optional-preference-based-contests)
and [age-scaled combat](lifecycle.md#optional-age-scaled-hunting-and-contest-damage),
which are not in published 0.1.0.16. It requires native lifecycle capability
version 20: rebuild an older extension to
avoid retired pursuit/cycle rewards, stale 210° geometry and missing reciprocal
mating sight, optional mate seeking, fresh general-consequence inputs or separate
aquatic resource growth/capacity, the GEP controller and shared case banks, or
aquatic land-target/stranding vision (with captured legacy water-target filtering),
or local same-species group sensing/preference contests and optional juvenile/
senescent combat damage. Group summaries,
read-only preference scoring and private learner execution
remain native; they introduce no Python callback inside the step loop.
Compatible historical
playbacks remain readable; [retired settings and ledgers reject explicitly](compatibility.md#retired-approach-feedback).

Initial native genesis uses the same fresh consequence-default resolver as
Python: missing general inputs/persistent totals are enabled, explicit controls
are preserved. Exact native checkpoint/import paths do not call that resolver
or alter captured layouts. Existing weights must match the complete input/scope
contract; no automatic padding is performed.

## Build and select

From a source checkout, using CPython 3.12 or 3.13 and a C++17 compiler:

```sh
.venv/bin/python -m work.build_native_engine
.venv/bin/python -m wtf run ppo --engine cpp --runs 2 --seed 100 --progress
```

Compilation is explicit; importing the package never invokes a compiler. Restart
existing Python processes after rebuilding so they load the new extension. Source
builds can include the engine with `WTF_BUILD_ENGINE=1`; `WTF_BUILD_NATIVE=1`
separately selects the existing C numerical kernels. Portable installations keep
the Python engine. `--engine python` explicitly selects it; explicit `cpp`
selection fails before starting when the requested configuration is unsupported.

The C++ session remains the CPU owner. Optional
[`--engine cpp --device cuda`](cuda.md#native-c-session-with-optional-cuda-math)
offloads physical dense minibatch forward/backward for supported PPO/masked-PPO
and DQN/DDQN configurations, including late adapters; world execution,
objectives, late gradients, Adam, inference and artifacts remain C++ CPU.
This is distinct from the established Python CUDA dispatcher. The
[native T4 measurements](native-cuda-performance.md) cover the pre-staging
dense-ABI-1 baseline with explicit numerical/continuation limits. Current host
CUDA API 2 accepts ABI 1 and current ABI 2; ABI 2 adds bounded pinned staging and
contiguous outputs while keeping synchronous copies and CPU learner ownership.
[Current staging validation](cuda.md#compare-staging-libraries-on-kaggle) still
requires NVIDIA before/after measurements.
C++17 support, Python development headers, zlib and liblzma development
libraries are needed when compiling. Native wheels must ship or resolve their
platform compression libraries. Portable Python installs and replay readers do
not require these additional build tools. See [installation](../INSTALL.md).

## Supported execution contracts

| Area | Native episode path |
| --- | --- |
| Learners | Non-neural GEP; Q-network, DQN, DDQN, QR-DQN, Discrete SAC, PPO, masked PPO, MAPPO, A2C, REINFORCE, GRPO, TRPO, recurrent PPO and LSTM PPO |
| Numbers | Neural FP32 model/optimizer storage with existing FP64 arithmetic; GEP case statistics use FP64 storage/arithmetic |
| World | Closed maps, resources, obstacles, terrain/elevation, swimming/current drift, day/night, hunting, contests, effort, starvation and deaths |
| Reproduction | Proximal mutual consent and fresh reciprocal sight, configured intent and age/cooldown windows, parental inheritance and rare child mutation |
| Inputs | V1–V8; configured top-k/FOV, personal movement history, scent, local witnesses and consequence scopes |
| Approach feedback | Lifetime ready-mate approach credit with private recovery budgets; retired pursuit/cycle checkpoints reject explicitly |
| Shared evidence | Species outcome tables, bounded contexts, optional persistent action totals and continuous/episode publication; private neural weights remain independent |
| Consequence heads | Fresh V7 late adjustment across all 14 learners; auxiliary outcome prediction remains ordinary/masked PPO only |
| Species | Arbitrary configured names; independent species/sex champions and private animal controllers |
| Modes | Training, evaluation, random baseline, frozen-brain evaluation and configured early stopping |
| Inspection | Recorded observations, predictions and sampled activations from native controllers; existing archived-weight explanation remains read-only |
| Artifacts | Existing checkpoint, champion, metrics and replay contracts through native streaming writers and compatible existing formats |

Native CUDA eligibility is narrower than native CPU support: ordinary/masked
PPO without auxiliary heads and DQN/DDQN can offload dense minibatch math;
other learners stay on CPU in mixed populations. All-ineligible CUDA requests
reject. GPU Adam/inference and inter-animal native GPU batching are not supported
in this stage. Native CUDA selects training mode only; evaluation/random remain
CPU. See the [ownership diagram and flags](cuda.md#native-c-session-with-optional-cuda-math).
Custom Python subclasses, monkeypatches and callbacks also require Python
execution. Selecting a backend does not make a new policy identifier, action or
observation contract available automatically. Unsupported execution is rejected
rather than dropping configured behavior.

Legacy FP64-stored controller continuation remains on the Python engine. The
native core preserves FP64 **arithmetic**, but its live model and optimizer
arrays use FP32 **storage**. Loading compatible older weights into a fresh FP32
run remains a warm start, distinct from exact legacy checkpoint continuation.

## Execution and ownership

![Python validates and reads artifacts around a native-owned experiment core, including initialization, all private CPU learners and episode chaining](assets/diagrams/native-ppo-episode.svg)

Python validates arguments/configuration and supplies a fresh randomization seed
when required. C++ resolves and loads saved model files and checkpoint state. C++ constructs worlds and private founders,
applies compatible warm starts, schedules world seeds, publishes episode-level
knowledge and initializes the next run's champions/controllers. Normal fresh
construction and `next_run()` do not create Python worlds or learners.

The CLI executes bounded native batches
of at most 250 steps, ending sooner at configured checkpoint/brain-save boundaries.
Python receives a small progress report between batches. Artifact scheduling,
encoding, compression and file writes stay in C++; there is no full state export
or Python learner construction at these boundaries. An optional native CUDA
backend is runtime-only: live CPU arrays are coherent before curation,
inheritance, XAI and artifact snapshots, while backend/workspace state is omitted
from checkpoints. Native next-run/session replacement retains the bounded
backend handle without adding Python callbacks inside execution.

The native world keeps an owned obstacle byte grid, immutable terrain, ordered
entity state, bounded sensory histories and species consequence knowledge.
Learners use separate typed parameter, optimizer and replay/rollout/trajectory
buffers; recurrent hidden state and GRPO trial randomness are private too. Immutable metadata/model records share native storage until a
write detaches them. Model import, snapshot and checkpoint transport keep explicitly
FP32 parameters in packed four-byte arrays; observation values and world
arithmetic are not narrowed. Public exports still contain ordinary
Python lists. Champion encodings can be reused while a private learner's
update counter is unchanged: live model arrays cannot be modified by Python.
That ownership rule differs from the reference engine's externally mutable arrays.

When recording is selected, native frames flow directly into the native delta or
binary encoder and gzip/XZ writer. There is no temporary JSONL spool on the CLI
path. Capture, retention, independent chunk decoding, inspector samples and
last-episode selection retain their existing contracts. Native checkpoint saves
visit one private controller at a time instead of exporting all controllers to
Python. Binary restore streams individual records and resolves the shared table
at the footer. The restored authoritative state still requires memory for all
live controllers; streaming removes the extra whole-file buffer.

C++ also writes metrics, manifests, episode summaries, seeds, consequence tables,
champion metadata and content-addressed model/configuration pools. The configured
retention rules remove only their designated recovery/champion files; all selected
playbacks remain. Existing Python readers and the JavaScript viewer consume these
artifacts without a migration or new format. Older Python projection/spool helpers
remain available for explicit compatibility calls, outside the thin CLI path.

### Native hotpath data and caches

The implementation uses typed, read-only phase views where repeated interpretation
was expensive. Each observation phase collects current animal coordinates, body
settings, species counts, mating readiness, occupancy, food cells and scent
indices once. Top-k selection, mating cues and personal histories share those
views. Visibility results belong to that observer and phase; nothing is reused
across steps, so target movement, food changes, births and deaths remain visible.
Target ordering, presence, occlusion and signed-zero observation values are exact.

| Data | Owner and bound | Refresh/invalidation |
| --- | --- | --- |
| Sensory projection and spatial lookup | One observation call; current cells, species and animals | Rebuilt for every observation phase |
| Animal ID → live slot | World; living animals only | Insert at birth; rebuild after removals |
| Effective species bodies | World; one current-tick entry per species | Rebuilt when the tick changes, including day/night modifiers |
| Observation layout | Immutable template contract | Shared by compatible controllers; contains no animal observations |
| Forward/backward/GAE buffers | Private learner; fixed network shape and configured batch/rollout | Reused scratch; recreated on restore, never shared as another animal's experience |
| Pending prediction and recurrent memory | Private learner; pending decision and configured recurrent width | Updated by its own decisions/learning; temporal state resets under the existing child/run contracts |
| Forward activation reuse | Private PPO learner; one input/model version | Exact input-bit and optimizer-update match; no shared learner state |
| Species consequence rates | Shared evidence owner; configured species/actions and bounded context tables | Continuous publication or episode boundary; context eviction does not discard enabled persistent totals |
| Champion model snapshot | Session; current private IDs and update counters | Replaced after updates; removed when the controller retires |

PPO bootstrapping evaluates the final critic row rather than every action output.
A compatible next-state forward pass can supply hidden activations for the next
choice while the private weights remain unchanged. This preserves reduction
order, FP32 storage rounding, RNG draws, KL gates and action probabilities.
Workspaces and derived caches are absent from saved checkpoints: they are rebuilt,
not inherited as training experience. Replay/rollout contents, recurrent memory,
pending decisions, target/reference networks, optimizer state, private RNGs and
published/staged shared knowledge are authoritative continuation data and remain
checkpointed under their existing contracts.

GRPO trial worlds can share read-only geography while keeping mutable bodies,
resources, RNGs, social publication state and trial observations isolated. A
trial's frozen policy choices do not advance the owning live controller's action
RNG, replay cursor or exploration schedule. MAPPO privileged context feeds its
critic only; actors continue to receive local observations.

## Query through Python

```python
from wtf import NativeExperiment, load_config

config = load_config("ppo")
config["seed"] = 100
config["world"]["max_steps"] = 200
config["experiment"].update(runs=1, world_seed_policy="fixed")

session = NativeExperiment(config)
session.run(100)                 # One native call, many complete simulation steps.
state = session.snapshot()       # Detached world data, no Python learner rebuild.
observations = session.observations

view = session.query()           # Full ordinary Experiment copy for existing tools.
for animal in view.world.animals.values():
    print(animal.id, animal.species, animal.health)

session.run()                    # Finish this episode in C++.
```

`snapshot()` and `observations` export detached data. `query()`/`to_python()`
restore a complete independent Python `Experiment`; use one query copy for a group
of inspections rather than restoring it repeatedly. Editing that copy does not
change the native session. `world` and `brains` convenience properties also return
query copies. Queries of the same session while `run()` is executing are rejected;
its native loop releases the GIL, but live mutable state is not exposed to races.

`NativeExperiment.restore(checkpoint)` imports a supported logical checkpoint.
`session.checkpoint()` exports one for native or Python continuation.
`NativeExperiment.restore_file(path)` restores directly in C++, and
`session.write_checkpoint(path)` writes without a Python state projection. Explicit
`restore()`/`from_experiment()` use the Python compatibility and validation path
before importing detached state; they are not calls made inside a native step.
The [configuration preflight](running.md#configuration-preflight)
validates fresh inputs without invoking this engine. It does not certify native
execution, a CUDA library, saved weights or exact checkpoint compatibility, and
does not replace native restore/import checks. External map files use the strict startup
decoder if they are resolved; captured defaults and artifact envelope
readers retain their existing contracts.

`next_run()` performs world/controller initialization, champion chaining and
shared-knowledge publication in C++. Ordinary CLI progress
reports remain Python work at batch boundaries; artifact state and IO stay native.

## Verify complete workflows

```sh
.venv/bin/python -m unittest \
  tests.test_cpp_value_policies tests.test_cpp_actor_policies \
  tests.test_cpp_world_features tests.test_cpp_sensing_features \
  tests.test_cpp_run_genesis tests.test_cpp_feature_integration tests.test_cpp_session \
  tests.test_native_artifacts
.venv/bin/python -m work.benchmark_native_engine \
  --presets ppo --steps 256 --runs 1 --repeats 3 --seeds 100 \
  --profiles headless replay --modes train evaluate
```

The benchmark alternates isolated Python/C++ workers, includes setup and artifact
work, checks full checkpoint/CSV/replay equivalence, and reports peak host RAM.
It preserves configured recording cadence. Raw measurements stay in ignored
`.cache/native-engine/`; see [performance](performance.md) for adopted results and
limits. Local measurements do not establish Linux or another interpreter's pass;
the native CI matrix validates those builds separately.

## Adding native support

The current core includes [selective food webs, habitats and V8 sensing](food-web.md)
in both engines. Food permissions, movement, stranding, founder placement, mating
and child placement execute inside C++; no per-animal Python callbacks are added.
The four-species coastal preset is an opt-in source configuration, not a migration
of existing V7 artifacts.


Keep Python as the behavioral reference. A new native feature needs explicit
configuration guards, private lifecycle state and differential checks for the
full checkpoint and replay, including births, deaths, restoration and episode
boundaries. Port initialization, diagnostics, frozen trial choices, model
signatures, target/reference state and heads as well as forward/backward math. Implement world/observation rules inside the core rather than calling
Python from the native step loop. The bridge owns conversion and the GIL; it must
not retain Python objects after import.

Adding an action, policy or observation adapter to Python does not automatically
add native execution support. Until its complete contract is ported, reject it
at native selection and use `--engine python`. See
[world/action extensions](extending-worlds-and-actions.md) and
[policy extensions](extending-policies.md).

## Inspect native phase costs

For an explicit diagnostic measurement, run a supported session with:

```python
report = session.run(250, options={"profile_native": True})
print(report["profile_native"])
```

This reports seconds for choosing, physics, observation, learning, champions,
lifecycle, metrics and native capture. It adds clock measurements, so use it to
locate costs rather than as the throughput benchmark. Timings are transient return
data; they do not enter checkpoints, metrics, recordings or viewer state. The
[paired workflow benchmark](#verify-complete-workflows) measures the uninstrumented
CLI path, including setup and artifact writing.

### Core species lifecycle

Species-level [aging](physics.md#optional-aging-and-life-cycle) and [youth drive/consent](lifecycle.md) run wholly in the
native world phase, with the same integer-derived individual onsets, increasing
health losses and death attribution as Python. It adds no Python calls, juvenile
state, observation fields or per-frame aging metadata. Existing snapshots carry
the seed/ID/age/health needed for exact continuation.

Fresh lifecycle defaults require a rebuilt extension advertising the lifecycle
capability. The wrapper rejects stale native binaries with the rebuild command
instead of silently ignoring youth rewards, safe consent persistence or fresh
mutual mating visibility. Captured absence of the mutual-visibility flag retains
legacy LOS behavior; exact restore does not inject the fresh true default.
Optional consenting targeting/aligned progress run natively with the same
nonrenewing lifetime budget. Omitted progress mode retains distance behavior;
these options add no observation slots, signatures or ledger fields.

## Native artifact jobs from Python

For applications that need native execution and saved artifacts together:

```python
from wtf import NativeExperiment, load_config

session = NativeExperiment(load_config("ppo"))
report = session.begin_artifacts("results/my-native-job")  # Must be a new folder.
completed = False
try:
    while not report["done"]:
        report = session.advance_artifacts(250)
        print(report["run_index"], report["tick"])
    completed = True
finally:
    session.close_artifacts(completed=completed)
```

The job owns episode transitions and its output directory. Do not call
`next_run()` while it is active. Closing an interrupted job flushes the partial
recording and marks it interrupted. Use explicit queries only when their detached
Python copies are needed; progress reports do not contain model weights or replay
chunks. File-based native continuation supports FP32-stored checkpoints; exact
legacy FP64-stored continuation still uses the reference engine.

## GEP execution and shared memory

[GEP](gep.md) runs matching, observed-return updates, bounded case retention,
private/species-bank queries and lifecycle entirely in C++. The Python wrapper
does not choose matches or update cases during native batches. Controllers
borrow one bounded bank per species. Control metadata does not materialize that
bank; checkpoints serialize it once. Typed case vectors and per-action bounded
heaps avoid full candidate-list storage. These are structural cost controls,
not an end-to-end speed guarantee. GEP uses FP64 case statistics rather than
neural FP32 arrays; its explicit non-neural support does not permit arbitrary
legacy FP64 neural models in the native backend.
