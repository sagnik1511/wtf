# Package and saved-artifact compatibility

[Saved brains](brain-library.md) · [Checkpoint structure](checkpoint-data-structures.md) · [Replay structure](replay-data-structures.md)

Package releases, internal rollout numbers and file-format versions describe
different contracts. Package version [0.1.0.16 is published on PyPI](https://pypi.org/project/wtf-wildlife-trial-framework/0.1.0.16/)
with a portable wheel and source archive. It includes the current built-in
learner/sensing/viewer contracts below; optional C++ and CUDA libraries require
separate supported source builds.
Four-component records under `docs/releases/` track implementation rollouts,
not importable-package versions. Binary magic, checkpoint envelopes, logical
state and observation versions each have their own version identifiers.

## Optional age-combat physics

Current source supports `aging.combat` only with aging enabled and an explicitly
configured combat `maturity_age_steps`, separate from reproductive maturity.
Absent sub-blocks preserve prior fixed hunting/competition damage exactly. The
factor uses existing age and deterministic private onset; it adds no model/body
field, signature change, replay stream or checkpoint ledger. Compatible brains
can seed a fresh enabled world, but its combat physics differs. Exact checkpoint
resume keeps captured rules. The current native wrapper requires capability 20;
rebuild older extensions. This option is not in published package 0.1.0.16.
No combat-age channel is added to neural or GEP inputs, and the existing
`Maturity` cue remains reproductive maturity, not combat maturity. Controllers
receive changed actual damage/rewards through ordinary feedback. Shape
preservation intentionally does not make every combat phase fully observable.
See [configuration, formula and overlap behavior](lifecycle.md#optional-age-scaled-hunting-and-contest-damage).

## Optional preference-competition rules

Current source supports `competition.mode: "preference"` with threshold and
score-temperature controls; it is not in published 0.1.0.16. Captured absent mode
retains challenge semantics. Preference mode forbids aggression and `challenge`
in its action menu. Explicit menu edits also need matching ordered brain inputs
and fresh matching weights; no automatic weight conversion is performed.
Native execution requires capability 20. Selected scores exist only within the
current step; existing checkpoint/replay formats retain their contracts. See
[configuration, costs and score interpretation](competition.md#optional-preference-based-contests).

## Optional group-input signature

The current checkout's neural V7/V8 `group_observation` block adds eight physical
inputs and records its resolved radius/neighbor bound in the model signature.
Absent settings preserve existing captured inputs; enabled/changed settings require
matching weights. There is no automatic brain migration. GEP does not consume this
block. The current native wrapper requires a capability-20 rebuild. Recorded features use
the existing replay codecs, and old recordings retain their own metadata. See
[the full contract](social-learning.md#optional-local-groups-and-learned-following).
This source feature is not included in published 0.1.0.16.

<a id="local-only-json-boundary-trial"></a>

## Startup JSON boundaries

The [startup-validation boundary](configuration.md#strict-startup-configuration-validation),
included in 0.1.0.16, changes fresh configuration JSON decoding and external
map-file resolution. Repeated object keys and non-finite JSON numbers
are rejected at those text boundaries. Programmatic fresh configurations retain
existing semantic validation/defaults, with clearer non-object/numeric errors.

Checkpoint, champion and replay envelope decoders, binary formats, checksums and
native restore/import checks are not replaced by this decoder or by the new
configuration-only CLI. Captured checkpoint configurations still pass their
existing raw validation; fresh defaults are not inserted during restore. A saved
configuration that still references an external map can encounter the stricter
JSON boundary when that map file is resolved. This qualifies the input-file
boundary rather than introducing a recovery/replay migration or broader native/
CUDA support. These input checks do not establish new long-run or GPU equivalence.

## Optional training capture and frozen evaluation

Package 0.0.2.9 supports `recording.profile` and evaluation `--freeze-brains`;
they are absent from the older 0.0.2.0 package. Replay/champion encodings are
unchanged. Old checkpoints restore with the freeze policy disabled; new logical
checkpoints retain it. Use feature-aware source when restoring profile-configured
checkpoints: older strict configuration validators reject `recording.profile`,
and older runtimes do not preserve the frozen-birth policy. Training-only outputs
contain no replay to convert; record a fresh evaluation for visualization.
See [training and inference](running.md#train-without-replay-then-record-inference).

## Scheduled-tail recording in current source

`--record-last-episodes` / `recording.record_last_episodes` is included in package
0.1.0.16 and was added after package 0.0.2.9. Older CLIs reject the flag and older strict
configuration readers reject checkpoints containing the optional field. Existing
checkpoints without it default to recording all episodes. Replay v1 and chunk
encodings are unchanged: recorded episodes keep their original numbers, and
existing viewer readers already support that subset. No older replay is deleted.
See [selection rules](recording.md#record-only-the-final-scheduled-episodes).

## Persistent consequence totals and private auxiliary heads

Current source optionally reads logical consequence state v3, wrapping v1/v2
context tables with fixed-size published/staged species/action totals. Legacy
imports seed totals only from surviving rows; lost evidence cannot be recovered.
Restoring v3 requires `persistent_action_totals: true`. Captured legacy omission and explicit false keep legacy table exports and
behavior; fresh normalization now defaults it to true. This logical version is separate from
the experiment checkpoint envelope version and binary codec magic.

PPO/masked-PPO `auxiliary_consequence` adds a versioned signature field and
`auxiliary_parameters` in champion models; recovery state also stores private
head optimizer arrays/counters. The actor's input/output layout is unchanged.
Champions with and without the head are not silently interchangeable. Existing
headless artifacts retain their readers. Use feature-aware source for the new
configuration/state; published package 0.0.2.9 predates it. Replay frame formats
remain compatible; optional diagnostic scalar fields may be ignored by old UI.
See [collective learning](social-learning.md#persistent-speciesaction-totals).

## Fresh general-consequence default

Fresh Python construction and initial native genesis resolve missing population
learning to enabled, persistent totals true, 512 contexts, a 16-step horizon and
continuous publication. Missing consuming-brain flags resolve true with
`species_action` scope. Explicit false, context/both, episode publication and
persistent totals false are preserved. A root disabled block prevents missing
flags from being injected; when opting out after loading an enabled preset,
set its consuming brain flags false and remove their `consequence_scope`,
`consequence_integration` and dependent auxiliary/late heads. Disabled template species stop collecting that
evidence as well; other consuming species remain active.

Raw validation, low-level World/layout helpers and exact checkpoint/native
restore/import retain old off/context/nonpersistent omissions. New inputs and
scope enter model signatures: use fresh or matching brains, with no silent
weight padding or cross-scope substitution. Stored recordings and checkpoint
formats remain readable; this adopts existing consequence-state formats rather
than creating a new codec. Current native execution needs capability 17.

## Separate aquatic resource budgets

Optional `aquatic_resources` gives water patches separate initial quantity,
growth, capacity and appearance. Captured configurations without this block
retain their legacy shared budget and plant appearance. New static settings live
in existing configuration metadata, without a new replay codec or per-frame
fields. Brain shapes stay unchanged, while numeric budget changes alter the
world's food supply. Rebuild stale native extensions for capability 17. See
[water resource configuration](food-web.md#water-resources-and-placement-limits).

## Fresh V7 late routing

The same compact late route is supported for opt-in V8. V8 additionally changes
visible category semantics and adds four physical habitat cues; matching V7
weights must not be relabeled or padded. See [food-web artifact compatibility](food-web.md#playback-and-saved-model-compatibility).


Fresh consuming V7 brains default to a private `late_consequence` adapter for all
fourteen learners. The recorded observation still contains evidence, while the
main actor/critic or recurrent cell receives only the physical/sensory prefix.
Categorical objectives use adjusted logits; value objectives use adjusted Q
scores with target adapters, and QR-DQN shifts each action's quantiles together.
GRPO has a matching frozen reference adapter. TRPO includes adapter parameters
in its Fisher product and KL-constrained line search.

Exact old checkpoints and captured next-episode settings retain missing adapters
as early-input networks. For an old-brain warm start in a fresh V7 setup, set
`consequence_integration: input`, remove `late_consequence`, and match the entire
saved signature. Switching routing does not migrate weights. Existing PPO/masked
adapter archives keep their parameter format; new value/GRPO recovery heads add
`target_late`/`reference_late` where required. Native lifecycle capability 17 is
required. The Python CUDA dispatcher excludes late-head jobs. Optional native
CUDA supports physical minibatch math for late PPO/masked-PPO without auxiliary
heads and DQN/DDQN while retaining late adjustments/gradients on C++ CPU. Other
native learners remain CPU; all-ineligible CUDA requests reject. No path silently
omits the adjustment. See [native eligibility](cuda.md#native-c-session-with-optional-cuda-math).

## Preset sensory promotion

Maintained run presets now select V7 compact observations with history off
(`movement_history_steps: 0`) and blended scent. Positive history remains opt-in;
this is a preset choice, and the existing runtime omission default stays zero. Their previous V1–V6/scent-free brain signatures do
not match the new defaults. Start fresh, load matching V7 weights, or run the
original captured environment for older warm starts. Exact checkpoint resumes
and existing playback use their saved configuration; no artifacts are converted.
The minimal baseline, archived-model example and named V5/V6 controls remain
available. Switching H>0 to H=0 removes the movement-summary block and requires
fresh or matching weights; no weights are silently truncated. Exact saved H>0
checkpoints and their playback remain unchanged. See [the migration guide](configuration.md#v7-sensory-preset-defaults).

## Historical sensory contracts

<a id="observation-v6"></a>
<a id="observation-v5"></a>

Readers preserve earlier numeric/soft layouts and their exact saved signatures.
Those layouts, older inspector sheets and settings are documented in
[historical reference](archive/index.md), not presented as current defaults.
Most presets use the [V7 contract](learning/v7-observations.md); the four-species
coastal preset explicitly uses [V8 relationship inputs](food-web.md#observation-version-8).

## Optional forward vision

`species.<name>.body.field_of_view_degrees` accepts 150, 180, 210 or 360; fresh omission
resolves by diet to prey 150° (`resource`) and predator 210° (`prey`). Exact
checkpoint restore/import preserves captured settings;
legacy captured omission remains 360°. No observation width, policy signature or per-frame replay
field is added. The body setting is saved once in experiment/replay metadata;
use the current viewer for the correct forward-field overlay. Older strict source
or package validators reject the new configuration field. Existing recordings
without it retain the original appearance and full visual range rules.

The field changes perception; fresh mating also requires mutual current sight.
It does not change physical movement, mating radius or consent. Compatible policy
weights may be reused, but performance under 360° does not establish performance
under 150°, 180° or 210°. Consequence knowledge uses an exact physical/body contract and
rejects a mismatching visual-field setting. The 210° field includes 15° behind
each side; older native extensions must be rebuilt because current wrappers
require lifecycle capability 17. Earlier 150°/180°/360° behavior is preserved. See [observation semantics](observations.md#forward-visual-field).

## Mutual mating visibility

Fresh reproduction defaults to `require_mutual_visibility: true`: both parents
must see each other under their own current visual settings. Dedicated mate
cues, existing approach feedback, physical reproduction masks and final births
use this gate, independently of general target top-k slots. Reachable candidates
outside mutual sight can produce `mate_not_visible`.

Explicit false and captured legacy absence retain prior LOS birth/mask rules
and one-way visual mate cues. Fresh config loading resolves the new default;
exact checkpoint restore/native import preserve captured rules. Observation
widths, policy signatures and artifact formats are unchanged. Current native
wrappers require lifecycle capability 17; rebuild stale extensions rather than
executing the old mating rules. See [the full rule](lifecycle.md#mutual-visual-access).

## Optional consent-priority and aligned progress

`mate_observation: "consenting"` ranks personally ready visible mates by observed
active intent, distance and ID. `mate_progress_mode: "aligned"` optionally adds
heading cost and stationary voluntary-turn credit to bounded approach feedback.
Fresh defaults/common presets remain `eligible` targeting and `distance` progress;
explicit nearest/zero controls remain available. Captured mode omission means
original distance behavior, including exact restore/native import.

Existing observation slots, signatures and model dimensions do not change. The
private checkpoint-only ledger still holds target ID, best cost and spent credit;
no per-frame ledger or new artifact format is introduced. There is no per-cycle
renewal or invented consent. Aligned credit is skipped for any step with forced
actor displacement, contest movement or drift, even after a successful walk;
this interruption guard does not change legacy distance semantics. Current native execution requires capability 17 to
avoid stale targeting/reward implementations. See [the formula and limits](lifecycle.md#learning-to-seek-a-ready-mate).

## Python runtime

The `ecosystem` → `wtf` import migration changes Python paths, not artifact formats. See the [complete import map](package-layout.md#migrate-existing-imports); old namespace aliases are not shipped.

The minimum is Python 3.12. Native CPU kernels support CPython 3.12–3.13 and must
be rebuilt for each interpreter/OS/architecture. Newer Python versions use the
reference backend until native equivalence is validated. Wheel metadata rejects
older Python installations; source-checkout imports also report the minimum.

Artifact formats and model signatures are unchanged by this runtime migration.
Existing supported checkpoints/brains/replays retain their readers. Moving a
checkpoint from Python 3.9–3.11 to 3.12+ can change its future numerical trajectory:
Python changed float `sum()` in 3.12. Native and reference calculations match
within each validated interpreter; this does not promise identical results
across Python versions. Keep the old interpreter and source revision when exact
historical continuation is required.

## Current reader capabilities

This table describes package 0.1.0.16 and the current source readers, not a
historical package matrix. The older 0.0.2.9 snapshot predates V7, private
auxiliary/late heads and other subsequently added features. Its installation
smoke check does not establish support for those additions; use 0.1.0.16 or
matching current source for this guide.
Platform coverage remains limited to the runtimes actually tested. See
[package verification](packaging.md).

| Artifact | Current source can read | Compatibility boundary |
| --- | --- | --- |
| Experiment checkpoint | Legacy logical state v1 JSON; compact `wtf-checkpoint-v2` envelope; binary checkpoint envelopes v3 (standalone) and v4 (optional shared metadata), inside supported plain/gzip/XZ transport | Decoders normalize to logical state v1; controllers/configuration must still be supported |
| Champion brain | `brain_artifact_version` 1, 2 and 3; library manifests 1 and 2 | v3 metadata references binary/XZ weights; older readers do not necessarily support it |
| Replay | `recording_version: 1`, legacy full JSON chunks, `wtf-delta-v1` chunks and current structured binary chunks, with supported none/gzip/XZ compression | Current binary magic is `WTFB` codec v1; keep the recording manifest, chunks and run metadata together |
| Brain inputs | Supported observation versions 1–8 with configured top-k | Algorithm, architecture, action order, observation version/top-k, optional movement/scent layout and other signature fields must match; V8 relationship/habitat inputs require matching V8 weights |

Use the loader appropriate to the artifact. A checkpoint restores world,
controllers, optimizer state, buffers and RNGs. A champion initializes weights
in a fresh world and starts fresh training state. A replay is for visualization
and analysis; it cannot restore training or recover unsaved activations.
Species/sex champion compatibility rules apply independently of file format.

For example, restore a checkpoint through the normal decoder:

```python
from wtf.storage.checkpoint_io import read_checkpoint
from wtf.experiment.runner import Experiment

experiment = Experiment.restore(read_checkpoint("results/EXPERIMENT/checkpoints/final.bin.xz"))
```

A final checkpoint may already be complete. Restore an unfinished checkpoint to
continue its remaining schedule; champion warm starts use `--brains-from` instead.
Do not rename a champion or replay file to make it act as a checkpoint.

## Release policy

- Each published package release must state which artifact versions it reads and
  writes. Adding a reader does not mean an older package can read new output.
- Patch releases should retain supported artifact readers and public APIs. A
  required incompatibility must be explicit in release notes; never silently
  reinterpret unknown fields/versions or substitute an incompatible model.
- Before `1.0`, minor releases may change APIs or simulation semantics. Document
  changed signatures/formats and a conversion path when one exists. Historical
  rollout numbers alone are not evidence of cross-version compatibility.
- Test representative legacy fixtures, current write/read round trips, complete
  checkpoint continuation and Python/JavaScript replay decoding before release.
  Do not label a historical package/artifact combination supported without tests.
- Loading successfully promises structural compatibility, not identical future
  trajectories. Exact continuation is strongest with the same source revision,
  Python/runtime, numeric backend and dependencies. Changed physics or floating
  arithmetic can change trajectories even when the file loads correctly.

Record the package/source revision, Python version, backend and original JSON
with experiments you intend to reproduce. Preserve original files before using
storage conversion tools. A new viewer can display only information actually
recorded; older recordings without activation, sex or event-position fields
retain their documented missing-data behavior.

## Moving artifacts between machines or Docker

Copy the whole experiment directory, including relative champion model pools and
metadata. Do not copy only an index or remove referenced model blobs. Results
mounted under `/data/results` in Docker retain their internal relative links.
CPU numeric weights and replay files are portable data; compiled `.so`/`.pyd`
kernels are platform/Python-specific and must be rebuilt or omitted on the
receiving machine. Use the Python fallback when the native backend is unsupported.

Optional [tracking senses](tracking.md) append inputs without changing base
observation versions. Enabled checkpoints require sensory state version 1 and a
runtime supporting those senses; older releases cannot resume these runs. Legacy
checkpoints without the options retain their existing restore path. Replays use
the current binary format; updated inspectors decode the optional input blocks.

Blended scent uses an explicit `scent_observation.mode: "blended"` signature
and nine inputs for all animals. Omitted mode retains the original separated
species/sex layout and canonical signature; old brains, exact checkpoints and
recordings retain their original behavior. Switching scent mode requires a
compatible brain, even when both layouts happen to have nine inputs. The
maintained tracking preset now selects blended mode; use an old run's recorded
configuration to resume its separated-scent checkpoint.

Binary checkpoint header version 4 requires its run-local `checkpoints/_metadata/`
pool and a runtime with shared-metadata support. Version 3 and older checkpoint
loaders remain supported by new runtimes. See [retention and portability](artifact-retention.md#common-metadata-and-portability). Replay formats and saved model signatures are unchanged.


## Discrete SAC, TRPO and LSTM PPO

Current source adds distinct `discrete_sac`, `trpo` and `lstm_ppo` model signatures.
They require readers that dispatch these identifiers; published 0.0.2.9 cannot
restore them. Existing algorithms and artifact formats remain unchanged. SAC
champions include both online critics; exact recovery also restores target
critics and replay. TRPO stores separate actor/value networks and accepted-policy
counters. LSTM recovery includes both hidden/cell memory and pending sequences;
GRU signatures are incompatible. See [complete policy contracts](additional-policies.md).

## Optional collective consequence artifacts

Current source adds an independent version-1 `consequences.json.xz` aggregate
export. Import validates exact species physical contracts and the prediction
horizon; it supplies no policy weights or optimizer state. Exact recovery instead
uses the single `world.social_state` checkpoint record, including bounded local
and pending histories. These optional input contracts require an implementation
supporting collective learning; older package versions cannot restore a new
configuration with unknown fields, despite unchanged base checkpoint/replay
container versions. Existing configurations/readers retain legacy behavior.
See [collective learning](social-learning.md).

## Experimental CUDA backend

The [optional source CUDA backend](cuda.md) changes execution, not artifact formats.
CPU remains the default; restored checkpoints start on CPU until CUDA is selected
again. Native CUDA currently supports training only; evaluation/random use CPU.
Device buffers are transient. GPU math can round differently, so trajectories
need not match CPU bit-for-bit. [Measured T4 validation and throughput](native-cuda-performance.md)
cover the pre-staging dense-ABI-1 source implementation; longer CPU/GPU checkpoint hashes differ. Current dense ABI 2 still needs NVIDIA old/new validation.
This is not a published GPU-support guarantee or proof of FP32 continuation parity.

The established Python CUDA source uses kernel ABI 3. New native C++ libraries
export supplemental dense ABI 2; native host CUDA API 2 accepts legacy dense ABI
1 for controlled baselines. Rebuild the host and library together:

| Native host | CUDA library dense ABI | Result |
| --- | --- | --- |
| Host CUDA API 1 | ABI 1 | Original source baseline |
| Host CUDA API 1 | ABI 2 | Explicit rejection; rebuild host |
| Host CUDA API 2 | ABI 1 | Accepted legacy baseline/rollback |
| Host CUDA API 2 | ABI 2 | Current contiguous outputs and pinned staging |

Python ABI 3 alone does not establish native dense compatibility. ABI 2 adds
transient output/staging buffers, not model or checkpoint fields. The combined
workspace budget accounts extra device outputs and requested pinned host
payloads; it is not total RSS/VRAM. Tight budgets may evict or reject earlier.
Allocation failures are explicit, not a pageable fallback. See [buffer ownership
and before/after testing](cuda.md#contiguous-outputs-and-pinned-staging).

Optional `--cuda-precision fp32` changes GPU arithmetic, while model and optimizer
storage remains FP32 as before. Backend choices remain transient; resume
explicitly selects CUDA/precision again. The following device-optimizer
publication contracts describe the **established Python dispatcher**; native
C++ CUDA keeps its optimizer on CPU. Python ordinary/masked PPO publishes
device-trained weights and Adam state at the completed rollout-update boundary.

DQN/DDQN CUDA updates now publish online/target weights and private Adam state
before returning to world consumers. `--cuda-optimizer cpu` keeps the host-optimizer
comparison path; this transient option is not serialized. Rebuild native CPU kernels
to enable the exact bulk FP32 gradient-widening helper. Existing CPU extensions
without the helper retain the previous conversion fallback.


## Compact V7 models

Observation V7 has distinct numeric summaries, an ordered species-action contract,
and optional late-consequence adapter metadata. Changing version, action order,
summary settings or enabling the adapter requires matching weights. V1–V6
readers and saved artifacts remain supported. V7 champions retain the adapter's
weights; checkpoints additionally retain its private Adam moments/counter and
unchanged sampled evidence. No legacy replay or checkpoint migration is needed.


## Native episode backend

The [C++ CPU engine](native-engine.md) uses the existing logical checkpoint,
model-signature, metrics and replay contracts. Current source covers fourteen neural CPU learners and non-neural [GEP](gep.md), V1–V8 sensing, terrain/day-night/contests, configured
social/consequence knowledge, and the auxiliary/late heads supported by
ordinary/masked PPO. Native genesis and next-run chaining preserve the same
seed, founder, inheritance, champion and publication contracts. Package
0.1.0.16 includes this optional native implementation; local validation and
workflow benchmarks retain their documented workload/platform limits.

| Boundary | Compatibility rule |
| --- | --- |
| Stored model/optimizer precision | Neural native controllers require FP32 storage and retain FP64 arithmetic; exact legacy FP64 neural continuation uses Python. GEP case statistics intentionally use FP64 storage/arithmetic. |
| Policy/input contract | Existing signature checks still apply; a backend switch does not make another algorithm, layout or action order compatible |
| Recovery/brains/replay | Existing formats/readers remain authoritative; no migration or discarded playback data is required |
| Native library | Rebuild for the interpreter ABI, operating system and architecture; never copy a host `.so`/`.pyd` to another machine |
| Custom Python hooks | Execute with the Python engine; C++ cannot honor Python subclass or monkeypatch overrides inside its loop |
| CUDA | Python dispatcher remains supported; optional native dense minibatch math supports ordinary/masked PPO without auxiliary heads and DQN/DDQN, including late adapters. C++ CPU retains world/objective/optimizer/inference/artifact ownership; [native limits](cuda.md#native-c-session-with-optional-cuda-math) |

Fresh native construction and episode chaining do not construct Python worlds or
learners. Explicit query/import/restore compatibility and batch artifact
projections still use Python. Detached query edits cannot mutate the active
native owner. Existing Python readers can inspect or resume its logical
checkpoints without a compiler.

Exact differential checks on a tested interpreter/platform are required for
execution parity. They do not establish universal cross-platform floating-point
agreement across libm implementations or compiler versions. Python remains the
portable default and fallback for unsupported execution contracts.

## Ready-mate targeting and approach feedback

Fresh configurations fill `reproduction.mate_observation: "eligible"` and
`mate_progress_reward: 0.5`; explicit nearest/zero preserves old targeting/rewards.
Captured omission on exact resume/import remains nearest/zero. V1–V7 network
dimensions/signatures are unchanged and prior brains remain loadable. V1/V2
have no mate slots. Reusing weights with new controls changes learning semantics,
not storage shape. Optional checkpoint `world.mate_progress` records only living
animals’ target/best-distance/spent-credit rows; it is private and restored exactly.
The new `mate_progress` event is preserved by generic replay codecs. Current
readers understand the new configuration; older packages may reject its new keys.
See [the complete contract](lifecycle.md#learning-to-seek-a-ready-mate).

## Retired approach feedback

The experimental `species.<name>.pursuit` object and
`species.<name>.reproduction.mate_progress_scope` field are removed. Fresh config
validation and Python/native world restore reject these keys, including explicit
old `false`/`lifetime` settings. For a **new experiment**, omit both keys and use
`mate_progress_reward` for the retained lifetime budget. This is not a migration
that promises the same training trajectory.

For exact continuation of an experiment containing retired settings, a
`pursuit_progress` world ledger or four-value cycle mating ledgers, use the earlier
implementation that wrote it. The current version rejects those states; it does
not silently drop budgets or reinterpret cycle credit. Ordinary historical
checkpoints without these experimental settings/state retain their contracts.

Old playbacks remain readable, including `pursuit_progress` events and reward
reconstruction. Brain shapes are unchanged by this removal; normal signatures
still determine whether saved weights can initialize a new experiment. Auxiliary
consequence heads, late adapters, lifetime mating credit, radius and consent are
unaffected. Rebuild the C++ engine: current wrappers require lifecycle capability 17.

## Aquatic visual target cells

Fresh aquatic species receive `habitat.vision` without a legacy vision switch.
Dry target cells have an additional `land_radius` cap of 2 by default, whether
the observer is in water or on dry ground. Water-to-water reach remains normally
configured. A stranded observer additionally has a default `stranded_radius` of
2 for all targets and `stranded_animal_limit` of 1 globally nearest visible ID.
Range/FOV/walls and physical eligibility keep their existing contracts; resources
have separate slots. Navigation danger, scent, dry-ground movement and stranding
harm are unchanged, as are input scales, widths and dynamic replay payloads.

Fresh loading fills missing land_radius with 2 even in an explicit vision
object. Exact restore does not fill it: captured omission of the vision object
retains ordinary sight, and older captured vision objects without land_radius
retain their earlier cross-shore reach plus their stranding controls. Explicit
legacy `water_only_vision: true` still restricts all targets to water; false
retains ordinary sight. Do not combine the switch and vision object. Native
execution requires capability 17. See [aquatic sight](food-web.md#aquatic-visual-cells).

## General Experience Policy

GEP is a separate non-neural algorithm, identified by `type: "gep"`. Its model
signature includes ordered actions and the complete compact scene/projection and
matching contract. Changing named-species order, distance bands or direction
count changes compatibility; neural weights cannot be relabeled as cases.

Champion models store private learned prototypes. Exact checkpoints additionally
restore private pending returns/RNGs and shared species banks once. Saved replay
samples contain compact matching explanations, not full banks or neural hidden
activations. Archived champion explanations therefore have private evidence only.
Native GEP execution needs capability 17; existing neural/replay formats remain
supported. See [GEP storage and recovery](gep.md#inheritance-saved-brains-and-exact-recovery).
