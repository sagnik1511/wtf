# Animal brain activity and archived-model explanations

[Playback and inspection](viewer/playback/index.md) · [Viewer and storage](viewer/index.md)

[Playback](recording.md#visual-agent-inspector) · [Saved brains](brain-library.md) · [Performance](performance.md#sampled-animal-activations)

Select an animal on the board, or enter its **Animal ID** and click **Inspect**.
**Watch animal brain** shows that animal's own sampled predictions as replay
plays: neural activations for neural learners, or matching evidence for GEP. **Explain saved brain** opens the separate archived-champion comparison.
These are different data sources; the recorded activity view needs no champion
archive or explanation API request.

To edit several inputs outside playback, open the separate [saved-brain input
playground](#saved-brain-input-playground) from an archived explanation.

## GEP matching explanations

[GEP](gep.md) has no neural activations or gradient routes. The inspector and
Watch window show its compact scene, expected-return scores, retained memory
sizes and actual matched cases. A saved champion explanation or input playground
uses the champion's **private** case bank; it does not silently restore the live
species bank. Read [the data-source and inference limits](gep.md#inspect-replay-and-saved-memory-predictions)
before comparing those outputs with a replay sample.

`record_activations` controls neural visualization arrays. GEP's compact match
summaries follow ordinary diagnostic sampling; use `gep.diagnostics_matches`
and diagnostic cadence to bound them. Full case banks stay in models/checkpoints.

## Recorded animal activations

![Animated vector demonstration: animal brain; illustrative states, not an experiment recording](assets/viewer/animation-animal-brain.svg)

This animated vector demonstration uses the current inspector and network drawing
components with illustrative inputs, action scores and activations. It is not a
saved animal, measured inference or evidence of learning. The actual playback
behavior described below is unchanged. [Sources and regeneration](assets/viewer/README.md#animated-vector-demonstrations).

The [inspector appearance sheet](viewer-visual-reference.md#inspector-and-brain-views) shows the radar, output bars and rank-based network display.

![Actual animal activity is sampled into compact diagnostic arrays and displayed for the selected animal during playback](assets/structures/animal-activation-replay.svg)

New recordings capture hidden-layer activations for living neural controllers whenever
normal brain diagnostics are sampled: the first recorded frame of each chunk,
the configured diagnostic interval, and forced final samples. The inspector
puts observed inputs and action scores first, with rank-based structure detail.
**Watch animal brain** opens a larger window with play/pause, next-frame and
backward-step controls. For samples with valid saved late-consequence diagnostics,
this window shows the same **How consequences change the decision** component as
the sidebar: main-net scores, consequence markers, adjusted scores and the final
prediction. It updates with each recorded brain sample; older or incomplete
samples retain their prediction bars. Small brains show the whole structure; deeper-unit maps
are available under Advanced. The view
follows the selected animal and refreshes when a new diagnostic sample arrives;
body and brain-sample steps are displayed separately. There is no interpolation
between samples and no additional explanation timer or server inference.

The expanded window decodes the current observation once and reuses that
render-local view for the input summary and consequence evidence. Network
structure validation remains independent. The decoded view is not cached across
redraws and adds no saved data. See [viewer input
reuse](performance.md#replay-brain-window-input-reuse).

Samples describe the model's next-decision prediction at the recorded state,
after that simulation step's learning update. They do not reconstruct the action
already taken or prove that an animal understood its environment. Policy scores,
Q estimates, masks and value/quantile fields retain their existing interpretation.
MAPPO records its local actor's hidden layers; the separate central critic is not
shown as an action route. Recurrent PPO records prior GRU memory and resulting activation. LSTM PPO
records its prior hidden/cell state and resulting hidden/head activations without resetting or
advancing the live controller.

The new diagnostic field is deliberately small:

```text
activations
├── version: 1
├── layers: [hidden_layer_0[], hidden_layer_1[], ...]
└── recurrent_prior: [...]  (GRU h; LSTM concatenated [h, c])
```

Only these visualization arrays are rounded to FP32 before storage. Learning,
world physics, model weights and existing observations/prediction scores retain
their existing precision. The codec then stores the sampled values losslessly
using its existing typed-array and compression support. Inputs and outputs are
already in diagnostics and are not duplicated; weights, gradients, connection
matrices, optimizer state and training experiences are not added.

`recording.record_activations` defaults to `true`. Set it to `false` to keep the
previous smaller diagnostic payload. Set `diagnostics_every_steps` to a larger
interval for fewer samples, or zero to omit diagnostics and activations entirely.
No diagnostic capture runs on unsampled frames. Recording itself must be enabled.

Older recordings cannot recover hidden activations that were never saved. Their
actual recorded predictions remain available, with an explicit missing-activation
message rather than a failed archive load. Selection/death/run changes and
backward seeking clear or replace the displayed sample; future samples are never
used. Newborns appear when alive at a diagnostic sample. Restart training/start a
new recording for this field, then refresh the viewer. The window also works for
new recordings that saved no champion archives.

## Archived comparison

![Animated vector demonstration: archived brain; illustrative states, not an experiment recording](assets/viewer/animation-archived-brain.svg)

Here the archive stays fixed while the selected animal's replay observations
change. The changing input sensitivities, predicted returns and activation
colors belong to that archived model evaluated on each sample. Gray action bars
show the animal's separate recorded scores. Local sensitivity is not causal
importance; the vector demonstration uses illustrative scores and is not a reconstruction of historical weights.


The remaining sections describe **Explain saved brain**, which analyzes a chosen
archived species/sex champion. **Follow replay samples** is enabled by default:
opening the window leaves playback running, and its own play/pause, step and back
controls advance the same playhead. Weighted routes, activations, predictions and
local input sensitivities update when the selected animal's recorded observation
sample changes. The archived weights stay fixed for the selected run/criterion.
These re-evaluations are separate from that animal's recorded activity.

Uncheck **Follow replay samples** to pin the displayed observation. Applying a
what-if automatically pins that observation and pauses playback; checking Follow
again clears the override and returns to the latest selected sample. At high
playback speeds intermediate observations may be skipped to keep work bounded;
the header states the observation actually explained. While following,
selection/run changes or missing observations clear incompatible displays. An error stops automatic
retries; use **Retry** after fixing missing data or restarting an outdated server.

This following behavior adds **zero saved recording data**. It reuses existing
observations and champion artifacts. Older recordings can therefore use it even
when their hidden-activation samples were never recorded, provided their
observations and matching champions are available.

## Saved-brain input playground

![Schematic: grouped recorded inputs become a private draft, then read-only champion inference compares original and edited predictions](assets/diagrams/saved-brain-input-playground.svg)

This diagram describes data ownership and requests; it is not a measured experiment.
The playground is a **separate viewer URL**, independent of the replay playhead:

1. Load a saved recording, choose a run and select an animal.
2. Click **Explain saved brain** and wait for the archived explanation to load.
3. Click **Open input playground**. A new tab captures that rendered recording,
   run, animal, frame index and champion criterion.
4. Edit any combination of inputs. The **Edited local observation · schematic**
   view updates immediately; click **Run prediction** once to refresh model
   outputs. Moving a slider or changing a checkbox sends no inference request.
5. Compare the original-input prediction with the edited-input prediction, or
   click **Reset inputs** to restore the recorded values, local view and baseline.

**Restart the viewer server after updating this feature**, then refresh the page:
the grouped-input API is implemented in Python as well as JavaScript. The page
shows restart guidance if an older server rejects the grouped override request.
Use **Reload brain** to retry after resolving a missing archive or server error.
This page needs the running replay server; GitHub Pages hosts its documentation,
not saved-brain inference.

The URL shape on that viewer server is:

```text
/playground.html?recording=<recording-id>&run=<run-number>&animal=<animal-id>&frame=<frame-index>&criterion=<criterion>
```

`frame` is the saved frame index, not the simulation tick. Use the generated link
to capture a valid context. On the default server its origin is
`http://127.0.0.1:8000`; retain your configured origin/port otherwise. The tab does
not follow or control playback, and later selection/seek changes in the original
tab do not retarget it. Its URL retains a successfully loaded criterion, so a
refresh keeps that choice. Draft input edits are not included in the URL or saved.
The original dialog's single-input what-if draft is not transferred: this page
starts from the actual recorded observation.

### Keep one saved-brain revision per comparison

The initial report includes an opaque `model_revision`, and edited requests echo
that token. It is response metadata, not a new field written into champion or
replay artifacts. If ongoing training replaces the selected champion, the server rejects
the comparison with **Saved brain changed. Reload brain before comparing edited
inputs** rather than comparing two sets of weights. Click **Reload brain** to
fetch the current archive, reset the input draft and establish a new baseline.
A response revision mismatch is rejected in the browser too.

This guard creates no model snapshots/history and does not reserve old weights
indefinitely. It identifies the prepared model used for this comparison. Current
servers return revisions for legacy readable champion artifacts too. Old API
requests without the optional guard remain compatible; the playground itself
requires the token. If an older server supplies no revision, restart the playback
server and click **Reload brain**.

### Grouped controls and initial values

Every control is initialized from the captured animal's recorded feature vector,
not a zero-filled example or generic species defaults. The champion criterion
picker reloads a matching model for that recorded species/sex and resets the
draft to the same observation. Its source champion and observation step remain
visible; they may belong to different animals or times.

| Input kind | Control and meaning |
| --- | --- |
| Recognized binary flags | Checkbox for blockage, presence, readiness, consent and immediate opportunities when the recorded value is 0 or 1 |
| `Sex` at −1/+1 | Female/male dropdown; changing this input does not change the selected species/sex champion bank |
| Other normalized values | Slider plus an exact numeric box, accepting finite values in [−1, 1] |
| Unknown, legacy or soft-membership cues | Continuous controls preserve their numeric nature rather than inventing a binary/category rule |

Groups cover body/movement, visible targets, terrain/opportunities,
mating/readiness, optional history, scent, local witnesses, general consequences
and context consequences. Only blocks in the saved contract appear. Initial
values and feature indices are available on hover and through accessible control
descriptions; focusing a row also reveals its original value. Group headings show
input counts, while edited rows and the modified-input badge identify the draft
changes without repeating metadata beside every control. Sliders step by 0.001;
the exact numeric box accepts any valid finite value in range. Valid numeric typing
updates the draft and local preview immediately while preserving the typed decimal
or scientific text and caret until the value is committed. Incomplete input stays
editable; invalid committed text returns to the last valid draft value. Untouched
inputs retain their full recorded precision even if a slider's visual position
snaps to a step. A recorded
value outside the editable range is retained until explicitly changed; loading
does not silently clip the saved observation.

Inputs remain independent. For example, clearing a target-presence flag does not
rewrite its coordinates, and changing a consequence confidence does not generate
physical evidence. This lets you test the archived model's response but can
produce combinations no valid world would generate.

### Workspace layout

![Illustrative three-panel playground: grouped observation controls, immediate local schematic, and original-versus-edited predictions](assets/viewer/playground-workspace.svg)

[Open the full-size adaptive SVG](assets/viewer/playground-workspace.svg). This is
a controlled illustration of the wide-screen interface, with selected controls
and authored probabilities. The radar/scent drawings and comparison formatting
use the actual viewer components; it is not a recording or measured model result.
The same SVG adapts to the documentation's light/dark theme. See
[asset sources and regeneration](assets/viewer/README.md#sources-and-regeneration).


The compact header and saved-champion toolbar sit above three separate cards:
**Observation inputs**, **Local view** and **Predictions**. At widths of at least
1,200 pixels they appear side by side. From 761 to 1,199 pixels the input card
stays on the left, with the other two stacked on the right; narrower screens stack
all three. Each panel scrolls independently so long target lists do not push the
preview and predictions down a single long page. **How it works** keeps the
workflow and interpretation limits available without repeating them throughout
the controls.

### Immediate local observation preview

The **Local view** card draws the current input draft as an edited, hypothetical
schematic using the inspector's existing observation decoder and radar/gauges. It
refreshes locally on each control edit, initial load, reset and criterion reload. It also appears if layout metadata arrives after the brain
report. The prediction comparison keeps its last evaluated result until you
click **Run prediction**; immediate preview movement is not a new model inference.

The preview shows normalized food/prey-role/predator-role and mate slots, heading
and configured field of view, energy/health, blocked-direction flags, local
terrain/neighbor and mating/opportunity cues. The compact view keeps the radar,
legend, energy/health, blockage chips and available scent visible; expandable
details hold terrain/readiness/opportunity cues and movement-memory/scent detail.
Their open/closed choices survive draft edits, Reset and layout-metadata redraws
within the playground.
Optional history and scent displays appear only when present in the saved layout.
Changing presence can hide a marker; changing a coordinate moves its input representation. These are edited,
hypothetical observations, not a reconstructed world map. The page does not
recover terrain walls, unseen cells or paths, recompute line of sight/visibility,
move real animals, or recalculate action masks/eligibility.

One recording-metadata GET runs alongside the initial brain request. The page
retains only the brain-layout and species contracts needed to interpret inputs,
not map rows or replay chunks. If metadata/layout is unavailable, the preview
shows a fallback message while input editing and explicit prediction remain
usable. Refresh the page to retry the metadata load. Draft redraws require no
additional server request, training or recorded data, and follow the existing
light/dark theme.

### Compare predictions, not simulated outcomes

For categorical models, blue output bars represent the **same archived champion
on original recorded inputs**; green bars represent that champion on the edited
draft. This baseline is not the animal's separately recorded prediction. Outputs
show probabilities and signed changes in percentage points; tiny nonzero changes
use scientific notation rather than rounding to zero. Value models instead show
numeric original → edited Q-return estimates and a signed return change, without
softmax or probability bars. If an extreme Q difference exceeds the finite number
range, the page says so instead of displaying a misleading numeric delta. The
output badge distinguishes **Baseline**, **Edits pending**, **Running**,
**Updated** and **Unavailable**, so editing a local schematic cannot be mistaken
for a fresh inference. When available, expand **Main net & consequence breakdown**
for raw main-network scores, consequence changes and final predictions, with its
evidence labeled **What-if evidence** for edited inputs. The disclosure retains
its open/closed state while results update. Its diagram and evidence controls are
built only when first opened, then reused on close/reopen for that displayed
report. A new result or Reset replaces the report; reloading releases the old
diagram immediately, including while a request is pending or fails.

The backend edits a private observation copy. It never changes recorded samples,
champion weights, cached model parameters, the simulated world or training state.
All unedited inputs and the recorded action mask stay fixed; eligibility,
visibility and geometry are not recomputed. For masked PPO, editing readiness or
target presence does **not** unmask reproduce/attack: choose a source observation
where that action was allowed to probe its final probability. Masked raw scores
and evidence remain visible in the late chart. Unmasked learners do not acquire
an invented eligibility mask from this page. Recurrent archived inference starts
from zero prior memory as in the existing explanation window. Neither output
differences nor slider experiments establish a causal ecological effect or
historical intent. No learning, replay fields or new recording artifacts are added.

The original single-input what-if in **Explain saved brain** remains available.
Use it for one local input change; use this separate page for grouped multi-input
drafts. Both are read-only archived-model inference, not simulation rollouts.

## What is being explained

![A selected observation and a matching archived champion feed a stateless analysis; recorded scores remain separate](assets/structures/brain-explanation-flow.svg)

The inputs come from the selected animal's most recent recorded diagnostic at
or before the displayed frame, within the loaded chunk. The dashboard shows both
the body step and diagnostic step. The model comes from that run's matching
species/sex champion archive, using its configured selection criterion by
default. Other available criteria can be selected explicitly. Arbitrary species
names and species/sex-specific model choices are supported.

The archived champion may belong to another animal, a later step, or a retained
winner from an earlier episode. Its source animal, run, step, criterion and model
generation are displayed. It is **not a reconstruction of the selected animal's
historical weights or thoughts**. Gray prediction bars show the animal's actual
recorded predictions for comparison; colored bars show fresh inference with the
archived model. Neither is necessarily the action sampled during exploration.

No historical weights are invented. Missing archives, omitted diagnostics,
unknown sex, incompatible inputs/actions or absent animals produce an explanation
message while normal playback/inspection remains available. Saving more replay
frames does not recover weights that were never stored.

## Reading the visualizations

| View | Meaning |
| --- | --- |
| Whole structure / summary | All units when hidden rank ≤ k (default 2), otherwise a stage-size summary; connections show declared topology, not weight strength |
| Advanced weighted routes | Selected observation → hidden → output paths; hover nodes for activation, bias where applicable and output sensitivity |
| Connections | Up to three strongest incoming links among displayed units; color shows the sign of `input activation × weight`, and thickness shows magnitude |
| Input influence | Top normalized inputs ranked by absolute input × local gradient of the selected action's probability or expected return |
| Prediction comparison | Archived-model probabilities/Q estimates beside the selected animal's recorded predictions |
| Advanced activation maps | Every unit in each displayed layer; sign by color and intensity clipped at absolute activation one |
| What-if input | Re-evaluate the same archived model after changing one normalized input; other observations and recorded masks remain fixed |

The route graph shows up to 12 influential units in each hidden layer, selected
by absolute activation × output sensitivity. All units still participate in
inference. Hidden units have no assigned biological meanings, and omitted edges
are not zero weights. The value head may appear in actor-critic output maps, but
has zero sensitivity when explaining an action probability.

For a selected action score `s(x)`, the feature display computes
`influence[i] = x[i] * ∂s/∂x[i]`. The reverse pass includes tanh derivatives and,
for policies, the softmax competition between allowed actions. This is a local
sensitivity estimate, not a causal claim, an additive decomposition of the
prediction, or a measure of learned biological knowledge. Zero-valued inputs
have zero input×gradient even when their derivative is nonzero. Large changes
can leave the local approximation; saturation can make gradients small.

The explanation window's single-input what-if accepts one finite value between
−1 and 1; the [input playground](#saved-brain-input-playground) accepts a grouped
draft under the same per-value bounds. They do not advance
the world, recompute visibility, move neighbors, change health/energy bodies,
re-evaluate mating/swim eligibility or retrain weights. Changing one feature can
create an observation that no valid world could produce. Reset restores the
original recorded inputs. The recorded comparison bars never change.

## Worked activation example

![Illustrative weighted energy and predator-presence inputs flow through tanh units to action probabilities, followed by signed local sensitivity](assets/structures/brain-activation-example.svg)

This is a controlled mathematical illustration, not an animal's measured brain.
The two active input columns, biases and tanh units produce raw action logits;
softmax compares both logits to obtain the displayed probabilities. The reverse
pass targets **move backward** and reports each input times its local probability
gradient. The values were checked through the production archived-inference
path and against finite differences. Other input columns and the value head are
omitted for clarity. See the [asset provenance](assets/structures/README.md).

## Algorithm-specific interpretation

| Algorithms | Interpretation |
| --- | --- |
| DQN / DDQN / `q_network` | Tanh hidden state and action Q values; exploration may choose a different action |
| PPO, A2C, REINFORCE, GRPO | Feed-forward policy activations and normalized action probabilities; GRPO reference policies/trials are not reconstructed |
| Maskable PPO | Uses the selected diagnostic's recorded action mask; masked probabilities and their gradients are zero |
| QR-DQN | Routes end at return quantiles; the action chart and attribution use each action's quantile mean |
| Recurrent PPO | Explicitly resets prior GRU memory to zero because archives store weights, not the animal's historical recurrent state; exposes update/reset/candidate/current-state maps |
| MAPPO | Explains the local actor only; its independent centralized critic does not select actions |
| Discrete SAC / TRPO | Explains the local actor; separate critics are not displayed as the selected action route |
| LSTM PPO | Archived analysis uses zero prior hidden and cell state; recorded replay activity instead uses the actual saved prior state and sampled activations |

For zero-state GRU analysis, reset gates are displayed but multiply zero prior
memory. GRU links represent a local Jacobian times the input, rather than an
additive decomposition through a dense layer. The header and tooltips distinguish
these routes. This view does not establish how recurrent memory affected a
historical decision.

## Late-consequence explanations

For late models of every supported learner, archived inference applies the saved
adapter to the selected saved observation. Categorical models normalize final
logits; value models expose actual adjusted Q returns. QR-DQN shifts all quantiles
for one action by its residual. The explanation includes base action scores,
signed residuals and final scores; local input
sensitivity propagates through both the physical route and the late evidence
route. It does not substitute current live species tables. Masked outputs retain
zero action probability/sensitivity. A nonzero residual does not establish a
causal plan or improved behavior. See [the complete routing description](learning/consequence-pipeline.md#late-consequence-adjustment).

The shared comparison shows one action per aligned **main-network raw score /
signed consequence marker / adjusted score / final prediction** row. Policy
logits remain raw until the final prediction applies the recorded mask and
softmax; Q values never pass through softmax. Up/down triangles identify positive
and negative changes; a circle identifies zero. Click or use Enter/Space on a
marker to focus its evidence, including masked actions. Its top-action summary
describes the highest eligible prediction, not necessarily the sampled action.
An action selector reveals the saved local/general/context evidence behind that
sample; masked actions stay inspectable and zero confidence is labeled unknown.
These rates are evidence, not an attribution of the signed residual. During an
input intervention the panel says **What-if evidence**, so edited inputs are not
presented as untouched recorded evidence. The action focus persists during
playback and resets when the explained target changes. The separate
archived-versus-recorded prediction chart remains named as a different comparison.

[See the themed shared-component specimen](viewer-visual-reference.md#before-adjustment-and-after-late-consequences).
The example uses hypothetical values and adds no replay capture or neural work.

## Data access and cost

Archived inference uses
`GET /api/recordings/{id}/runs/{run}/explain/{animal}/{frame_index}`.
The separate playground also requests recording metadata once through
`GET /api/recordings/{id}` to decode its local schematic; it does not fetch replay
chunks or issue inference requests when input controls change.
`frame_index` is the run's recorded frame index, not a simulation tick. Optional
query fields are `criterion`, `action`, the paired legacy `feature`/`value`
override, `overrides` for a grouped draft, and the optional `model_revision` guard.
The two override forms are mutually exclusive. `overrides` is one JSON-list query
value containing `[index, value]` pairs, with at most `min(input_count, 2048)`
unique valid integer indices and finite numeric values in [−1, 1]. Boolean
indices/values, duplicate indices and invalid pairs are rejected before applying
any edits. Non-list values (including `null`), malformed and excessively nested
JSON return HTTP 400. The JSON text is capped at 60,000 characters.

For example, the decoded query value `[[0, 0.3], [1, 0.8]]` changes two inputs.
The client leaves legal numeric JSON delimiters unescaped inside this query value
so a large exact-value draft does not expand brackets/commas threefold and hit
HTTP request-line limits. Other characters/parameters retain normal URL encoding.
It also rejects a generated request path/query longer than 64,000 characters with
an **Edit fewer inputs** message. Limits are checked before issuing that request.
Use the opaque revision returned by the baseline report when pinning a request;
do not derive a token from a criterion name or input values.

Unsupported/duplicate query fields fail clearly. The server uses the same
published chunks and portable run-local champion indexes as playback. Binary/XZ
version-3 model references and legacy inline-weight archives with known sex are
supported; arbitrary external model paths are not accepted.

Archived comparison uses stateless weight arithmetic. The server never
instantiates a world, controller, optimizer or training replay buffer. This
archive-only path adds no capture hooks or weight snapshots; actual activity
uses the optional activation arrays described above. Neither path requires a new
dependency, checkpoint schema or model signature. Existing recordings support
archive comparison when their diagnostic/champion artifacts are present.

The browser retains one displayed explanation while open and releases it on
close. Requests are made on explicit control changes or new recorded observation
samples while following, not every animation frame. There is at most one request
in flight and one newest pending request; superseded pending work is discarded.
Stale responses cannot replace the current selection, and unchanged samples reuse
their charts. Body and explained-sample timestamps remain distinct. No snapshots,
extra replay fields or sidecar explanation files are saved by following. The server retains
at most two packed models totaling one million scalar parameters, plus two
selected-animal diagnostic contexts. File-stat keys invalidate changed
chunks/weights; shared weight blobs are reused across champion criteria. One
chunk is decoded on a context miss and released. See the
[optimization review](performance.md#on-demand-brain-explanations) for limits.

Repeated archived queries also reuse at most two lightweight champion headers,
each admitted only when its serialized metadata/reference is at most 64 KiB.
These hold model-cache keys, not duplicate weight arrays or extra prepared-model
owners. Every hit rechecks artifact and pooled-blob file identities; changed or
deleted files and prepared-model eviction fall back to the ordinary read path.
Champion indexes remain freshly read, and returned source metadata is detached
from the cached header. No edited prediction is cached. See
[playground data-flow reuse](performance.md#saved-brain-playground-data-flow).

Restart an existing playback server after updating this patch, then refresh the
page. No training restart, artifact conversion or native rebuild is needed.

## Input/output first and the rank threshold

The primary view shows what the recorded inputs describe and the action scores
they produce. Recorded animal activity presents input meanings and probabilities
or Q estimates; archived analysis presents local input sensitivity beside the
archived/recorded prediction comparison. Neither input values nor hidden-unit
colors alone establish causal importance.

**Whole structure when rank ≤ k** defaults to **k = 2**. Here, *rank* means the
number of hidden processing layers, not mathematical matrix rank or observation
`top_k`. A GRU memory block counts as one hidden stage in addition to its head's
hidden layers; MAPPO counts its local actor only. This is a viewer setting and
does not change observations, architecture, learning or saved data.

- Rank at or below k: show every input, hidden and output unit in the structure.
  Dense inter-stage connectivity is explicit for small diagrams and bundled when
  the total exceeds 1,024 links. Bundles represent all dense connections; they
  do not drop units or display individual weight strengths. GRU gates are
  represented as a memory block rather than expanded gate matrices.
- Rank above k: show the input → hidden-stage sizes → output summary. Individual
  neuron maps and bounded weighted routes remain available under **Advanced**.
- The same threshold control appears in the inspector and both brain windows;
  changing one updates the others without loading weights or requesting new
  explanations. Refreshing the page restores the default of two.

Topology comes from the declared architecture and existing activation arrays.
If an older recording lacks hidden activations, gray units explicitly show only
the declared structure; recorded inputs and output scores remain real samples.
No hidden activity or historical weights are invented. Colors use the values
available to each view: recorded scores for animal activity and raw model outputs
for archived analysis. Hover labels identify the stage/unit and value.

Advanced neuron maps, GRU details and selected weighted routes are built only
when their disclosure is opened, then retain that preference across samples.
The whole-structure drawing is topology, distinct from the Advanced route view's
limited set of signed weighted connections. The change adds no fields, snapshots,
API payload, recording bytes or simulation work.
