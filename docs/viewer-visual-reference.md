# Board objects and viewer guide

[Playback and inspection](viewer/playback/index.md) · [Viewer and storage](viewer/index.md)

[Playback guide](recording.md) · [Visual guide](visual-guide.md) · [Asset sources](assets/viewer/README.md)

Use this catalog to identify board objects, overlays and inspector graphics.
The examples are controlled specimens rendered through current viewer code.
The workspace map is schematic; chart values are illustrative, not experiment
results. The [animated vector demonstrations](geography.md#recorded-terrain-previews)
show controlled board states in motion.

## Find a viewer element

| Looking for | Section |
| --- | --- |
| Animal shapes, female/male colors, food, obstacles and event markers | [Board pieces and their meaning](#animals-resources-and-event-markers) |
| Rivers, elevation and the selected animal's visible area | [Terrain and current sight](#terrain-and-current-sight) |
| Sunlight and the time dial | [Day and night](#day-and-night) |
| Light/dark interface colors | [Interface themes](#interface-themes) |
| Board, sidebar, timeline and metrics placement | [Workspace and charts](#workspace-and-charts) |
| Observation circle, predictions and network diagrams | [Inspector and brain views](#inspector-and-brain-views) |
| Header logo and loading animation | [Project header](#project-header) |

The figures are embedded below. Open this guide from **Viewer and storage →
Board objects and viewer guide** in the documentation navigation. Use the site
light/dark toggle to change adaptive figures; comparison sheets intentionally
show several lighting conditions together.

## Animals, resources and event markers

[Food-web and habitat definitions](food-web.md) explain the new selective
omnivore, aquatic and flying roles. The controlled sheet includes each new shape
and the stranding death badge. Configuration defines feeding/threat edges; a body
shape is an identity/capability cue, not a forced behavioral policy.


This is the board-piece legend: animal pointers, resources, obstacles, selection
and lifecycle/competition events. [Open the full-size SVG](assets/viewer/board-objects.svg)
for a closer look. The controlled specimens include active starvation damage,
starvation deaths, prey/predator challenges, a shared-food contest and a
competition death using the current viewer drawing functions.

![Examples of current starvation damage, animal shapes and sex colors, resources, obstacles, selection, birth, kill, starvation deaths, heading and competition](assets/viewer/board-objects.svg)

| Appearance | Meaning |
| --- | --- |
| Circle / triangle | Resource-eating animal / prey-eating animal, regardless of species name |
| Land hexagon / aquatic diamond / flying winged chevron | Omnivore / aquatic body / flying body; habitat shape takes precedence over diet |
| Mint / blue circles | First resource-eating species: female / male |
| Coral / gold triangles | First prey-eating species: female / male |
| Thin light body outline | Male; independent of the larger white selection ring |
| Small dark dot | Heading, rotating with the body |
| Leafy green patch / bare rooted patch | Land or legacy resource; size and leaf count reflect recorded quantity relative to its capacity |
| Water-colored fronds / surface ripple | Configured aquatic algae / empty aquatic patch; independent water capacity controls fullness |
| Faceted slate rock | Blocking obstacle; its entire grid cell remains impassable |
| Small green dot beside an eater | Confirmed food gain; fades over four saved frames |
| Large white ring | Selected animal; selection drives the inspector |
| Cyan ring, plus and BORN | Birth at the child's recorded position |
| Red ring, cross and KILL | Killed animal's recorded position; hunter gets a gold ring |
| Solid gold double halos, dashed red ring and connector | Winner / loser of a same-species challenge at recorded fight locations; distinct from a hunting kill |
| Static amber ! beside a living animal | Confirmed positive starvation damage in the current saved frame |
| Green / amber ring, cross and STARVED | Starvation death of a resource-eater / prey-eater |
| Amber ring, cross and COMPETITION | Competition death, for either diet |
| DROWNED / AGED / legacy DIED | Recorded drowning / aging / unknown or legacy natural-death cause |
| STRANDED | Recorded progressive dry-ground death of an aquatic animal |

The active starvation mark uses current positive `damage_taken` events with
`cause: starvation`, never zero energy alone or a carried history. The selected
inspector reports current HP lost and contest won/lost details even without a
brain sample. Older or sampled recordings may omit those events. Marks are
static, follow the theme and remain static under reduced motion. Existing
playback storage and board layout are unchanged.

### Resource and obstacle motion

Food patches sway gently as replay steps advance; larger recorded quantities
produce larger, leafier plants. Depleted land patches show a small bare stem.
With [aquatic resource settings](food-web.md#water-resources-and-placement-limits),
water patches instead show algae fronds and a surface ripple; an empty patch has
only the ripple. Their fullness uses aquatic capacity, and surface algae do not
cast a tall plant shadow. `appearance: "plant"` retains the leafy style; old
recordings without the block retain their original shared budget and appearance.
Both glyphs follow light/dark themes. Obstacles have fixed faceted-rock geometry
with a faint changing surface highlight. The whole obstacle cell still blocks
movement; decorative gaps are not paths.

![Land plants, aquatic algae, empty patches, rock motion and reduced-motion specimens](assets/viewer/environment-objects.svg)

Motion is a deterministic function of saved tick and cell coordinates. Pausing
freezes it; seeking back reproduces the same phase. The viewer respects the OS
**Reduce motion** preference, including changes while open: sway and shimmer
become static while real quantity changes remain visible. Theme changes and the
existing day–night overlay still apply. This affects only drawing, with no extra
replay fields, asset downloads, timers or simulation work. Growth is shown only
when the recorded quantity changes; sway never invents food.

The legend uses configured species names and female/male colors. Extra species
receive generated colors; optional `display.color` and `display.male_color`
overrides are described in [species appearance](species.md#viewer-colors-and-metrics).
Legacy animals without recorded sex use the base species color; that color does
not establish their sex. Body color identifies species/sex, not remaining health.

Birth/death illustrations freeze age zero and omit the canvas glow; contest
specimens freeze age six to show different halo sizes. In playback, birth/death
rings expand and fade; gold winner halos expand while the dashed red loser ring
contracts at fixed recorded locations. Reduced motion keeps distinct static
contest rings. Banners identify recent events. They do not insert a simulation or playback delay. Marker placement
requires a recorded position; these examples do not imply inferred positions
for older recordings.

### River flow and feeding feedback

Short wave crests move along each water cell's configured flow direction. Still
water keeps stationary crests; existing current arrows remain. This is a
decorative direction cue, not an additional physics calculation or a speed scale.
A small green dot beside an eater marks a confirmed positive food gain, including
competition food priority. Hunting gains and unsuccessful eating produce no dot.
The dot fades over four saved frames, without extra delays or text labels.

The marker uses the eater's saved end-of-step position, including any drift. The
recording does not identify the exact plant consumed; the viewer never guesses
one. Missing eaters are skipped. Seeking rebuilds the same recent cues across
chunk boundaries. Reduced motion fixes ripple positions and dot size/opacity;
the event still appears and expires. Pause freezes both effects. Existing replay
files work when they contain the corresponding food-gain events.

![River current and food-gain feedback across saved steps](assets/viewer/river-feeding.svg)

### Optional social contests

![Food, path and aggression contexts with viewer highlights](assets/diagrams/competition.svg)

The [competition guide](competition.md) explains the default learned action and per-species opt-out,
physical eligibility, costs and outcomes. Contest outcomes use gold/red halos,
with no winner label on the board. The **COMPETITION** banner gives context and
step; the selected inspector retains exact won/lost, opponent and damage details.
The top **STARVATION** counter counts deaths, while **COMPETITION** counts
resolved contests cumulatively through the playhead. Sparse capture displays
the observed contest lower bound with **≥**. Markers and banners persist briefly
without pausing or resizing the board. Death badges clamp to canvas width; births
retain their lower board label.
Aggression needs no food or path objective and changes only the participating
animals through effort, health and resulting reward feedback.

## Terrain and current sight

![Flat land, blue river and flow arrows, elevation colors, wall-limited sight, water-directed sight and an enclosure gate](assets/viewer/terrain-and-sight.svg)

Water uses blue tiles with depth-dependent shading; sparse arrows indicate flow
direction. Arrow length is a display convention, not a speed scale. Dry elevation
colors are scaled against the map's maximum height, with sparse numeric labels.
Compare heights using their values rather than assuming the same hue means the
same height on different maps.

The translucent blue wash is the selected animal's **current** sight. Walls
occlude visibility rays and water can extend permitted directions. The board
still displays objects outside that wash: it is an inspection overlay, not
fog of war. The heading dot and configured field of view orient the highlighted
sector; captured 360° fields retain a circular footprint.
Elevation and other animals do not occlude sight. Aquatic `habitat.vision`
limits dry target cells to the configured land cap from either observer surface
(fresh default 2), while water-to-water sight keeps its configured reach. When
stranded, the whole geometric footprint also has its stranding cap (default 2). Its nearest-animal budget
limits model inputs, not how many animals the whole playback board displays.
The wash describes geometry, not a one-animal fog of war. Captured legacy
`water_only_vision: true` still limits highlighted cells to water; old omissions
and explicit false retain ordinary sight. See
[aquatic visual cells](food-web.md#aquatic-visual-cells). The
[physics guide](physics.md) explains the corresponding movement and visibility
rules; the [map gallery](geography.md) shows maintained environments.

## Day and night

![Board lighting at dawn, midday, dusk and night with the sunlight curve](assets/viewer/day-night.svg)

The example boards use the selected interface palette in both light and dark mode.
Optional [day–night cycles](day-night.md) dim the board and warm the low-light
periods. The time label follows saved world steps; night remains legible.
The sun/moon dial moves with saved frames and freezes on pause. It is hidden
when the cycle is absent or disabled. Species sight overlays and inspector costs
follow configured light effects.
The time card uses a free side gutter when it fits beside the board; otherwise
it sits above the inspector. It never overlays map cells or reserves extra board
height. The selected animal's observation status remains in the inspector.

### Object shadows

![Morning, midday, evening and reduced-motion object shadows](assets/viewer/object-shadows.svg)

An enabled cycle projects decorative plant, rock and animal silhouettes opposite
the sun. They shorten at midday and disappear at night. Reduced motion fixes the
footprint while sunlight still fades its opacity. The [day–night guide](day-night.md#decorative-object-shadows)
explains the saved-step behavior; these marks never change visibility or physics.

## Interface themes

![Light and dark interface palettes, including panels, input fields and theme controls](assets/viewer/themes.svg)

Use **Light mode / Dark mode** in the header. The preference is saved in the
browser and applies to controls, panels, dialogs, inspector views, chart axes
and the board grid/terrain. The selected theme appears first in the comparison; the labeled alternate
remains visible beside it. The board examples include midday and night in both
interface palettes.
Inspector radars, target legends, prediction histories, action bars, neuron
activations and archived-model sensitivity/route charts use theme-aware colors.
Cached or expanded charts recolor immediately on a theme toggle without seeking
or waiting for another diagnostic sample.

Event banners, canvas birth/death badges, end-of-recording messages, errors,
disabled controls and explanation notices use explicit foreground/background
pairs in both themes. Species legends retain colored marker symbols with neutral
text so bright species colors do not make their names difficult to read.
Movement-memory panels use compact headings; per-target details remain on hover.

It is independent of simulated sunlight; daylight lights the ground and night
dims it in either interface theme.

## Workspace and charts

![Schematic placement of recording controls, current totals, board, agent inspector, timeline, history and supporting panels](assets/viewer/workspace-map.svg)

Choose a saved recording and run before playing. The board and current totals
follow the playhead. **Metrics dashboard → Population & food** shows the
all-species overview through the current replay step, with food on its right
axis. The dashboard also holds per-species trends; the separate behavior analysis summarizes a run.
Species colors follow the legend. See [dashboard metrics](recording.md#per-step-species-dashboard)
for definitions and missing-data handling.

Current totals use one desktop row of compact cards, including the optional
omnivore total; narrower screens distribute them across consistent rows. The
board's border follows its actual map aspect ratio, with square cells and
transparent surrounding workspace rather than empty bordered side panels.
Competition, birth and end-of-recording notices overlay the board without
changing its dimensions. On a desktop the legend scrolls within its allotted
space when needed; on a phone the inspector moves below the board. These are
layout changes only: playhead, selected cell and recorded values stay unchanged.
The desktop workspace uses the available window width. Source/run selection,
loading and metrics stay above the board; playback/run navigation, seeking and
FPS share the compact timeline below it. The shorter legend/footer leaves more
height for the board without removing any species or event keys.

Beside the bottom-right expand icon, **Follow · 2×** tracks the selected
animal at a fixed zoom. Select by board click or **Animal ID → Inspect** first;
the control is disabled until an animal is selected. The animal starts centered,
then moves within an invisible central area spanning 40% of the viewport on each
axis. The camera pans only when its body center leaves that area, reducing
back-and-forth movement. Backward or nonconsecutive seeks recenter the view.
Background padding beyond map edges preserves the same rule. Terrain, animal
markers, trails and observation overlays move together; click picking follows
the camera. **Full board** switches follow off. An absent/dead/unborn selection
shows the whole map until it is present again or another animal is selected.
Follow is session-only and adds no recorded data. See
[follow controls](recording.md#follow-a-selected-animal) for seeking and reset rules.

The bottom-right expand icon opens **View board fullscreen**. Only the board,
Follow/exit controls and its painted effects remain, using the current light/dark palette; the clock,
inspector, playback controls and HTML event/end-status overlays are hidden from this view.
The same canvas/playhead continue running; **Space** toggles play/pause. Use the
exit icon or **Esc** to return;
unsupported/disabled browser fullscreen uses a page-filling alternative. See
[playback controls](recording.md#playback-controls) for the full interaction.

The **Resolution** selector beside playback offers **Auto**, **1080p** and **4K**.
It changes backing pixels while preserving map aspect, cell picking and the
same logical board layers. Auto follows window size, zoom and screen density
within a 4K bound; explicit modes supersample smaller boards. Select the mode
before fullscreen. A paused board redraws on resize or quality changes without
moving the playhead. This selector does not change charts, heatmaps or saved data.

## Inspector and brain views

For V8 recordings, top-k labels become **Edible animal** and **Threat**, and the
physical input layout includes four habitat cues. The basic-attributes panel
shows habitat, food targets and threats when configured. Saved-brain playground
controls use the same V8 names. These are recorded inputs/configuration; the
viewer does not discover food relationships or resume learning.


![Source-rendered sampled-observation radar, action score comparison and complete small-network structure, alongside a deeper-network summary](assets/viewer/brain-views.svg)

The observation circle plots sampled target slots relative to the animal; it
is separate from the current board sight overlay. The body step can advance
between recorded brain samples, so compare the displayed sample timestamps.
When a recorded terrain-depth input identifies a stranded aquatic sample, its
radar shades the configured stranded-radius cap. The current board wash also
shows the per-cell land-target cap; the sampled radar does not reconstruct the
shoreline. The numeric axes and target
coordinates retain their original configured sight normalization; the diagram
does not rescale the recorded inputs. Returning to water removes that sampled
cap when the next waterborne sample is shown. The current board overlay follows
the current frame independently. Inputs are normalized brain features, not
necessarily physical units.

**Watch animal brain** follows the selected animal's recorded inputs, outputs and
sampled activations during playback. When its sample has valid late-consequence
diagnostics, the expanded window uses the [same score/marker/prediction component](#before-adjustment-and-after-late-consequences)
as the sidebar; otherwise its recorded prediction bars remain available.
**Explain saved brain** instead evaluates
an archived species/sex champion on those inputs.
Its **Open input playground** link opens a separate tab with grouped controls
initialized from the captured observation, then original-versus-edited prediction
comparison after **Run prediction**. Its compact workspace separates **Observation
inputs**, **Local view** and **Predictions** into independently scrolling cards: three
columns on wide screens, inputs beside stacked preview/output cards at intermediate
widths, and stacked cards on mobile. Original full-precision values are available
on hover or focus, while modified-row accents and the count badge identify edits.
Its baseline revision guard requires
**Reload brain** if training replaces the selected champion, keeping each
comparison on the same model. It does not follow or control replay. Its edited
local-observation schematic
redraws immediately from the draft using normalized radar/gauge cues; only
**Run prediction** refreshes the model outputs. Status badges distinguish pending
edits from evaluated results; the expandable **Main net & consequence breakdown**
keeps detailed evidence available without crowding the comparison. The schematic
does not reconstruct
a terrain map, unseen geometry or a new action mask. See
[launch, controls and inference limits](explainability.md#saved-brain-input-playground).

Colored action bars in the archived explanation show that
archive's inference; gray comparison bars show recorded scores. Masked actions
are labeled. Value-based brains show action values rather than probabilities.

Inputs and outputs lead both views. With default **rank threshold k = 2**, a
brain with at most two hidden processing stages shows its whole structure.
Deeper brains show a summary, with detailed maps/routes under **Advanced**.
Here rank means hidden-stage count, separate from observation top-k. Green/pink
units show positive/negative activations; gray units mean unavailable activity.
Structure links show connectivity, not causal importance or weight strength.
The [brain guide](explainability.md) includes current-viewer clips of both data
sources and explains recurrent memory, weighted routes,
local input sensitivity, what-if inputs and unavailable data.

## Age-scaled combat attributes

With captured [`aging.combat`](lifecycle.md#optional-age-scaled-hunting-and-contest-damage),
the selected animal's basic attributes show **Combat power** (the current damage
factor), **Attack damage** when a base attack value exists, and **Contest damage**
when competition is enabled. These are potential next-action values at recorded
age, not a guaranteed hit/win or exact damage from a preceding interaction.
Actual damage remains available through existing events.

The read-only viewer derives the same private onset from the run seed and animal
identity using 64-bit integer arithmetic. Missing or unsafe/imprecise numeric seeds
suppress these optional rows rather than guess; exact decimal seed strings can
represent large unsigned seeds. Absent/disabled combat retains the previous
inspector. Existing light/dark attribute styling is reused, without additional
recorded fields, requests or playback buffers.

## Preference-mode contest display

[Optional preference competition](competition.md#optional-preference-based-contests)
reuses the existing winner/loser rings, context banner and COMPETITION event
counter for actual fights. Lower-preference passive retreat records a normal
explicit displacement with cause `yield`; it creates no combat winner label,
fight marker or competition-count increment. Food/cell priority by itself is not
a fight. The [decision diagram](assets/diagrams/preference-competition.svg) separates
priority, conditional fighting and safe yielding. Existing playback formats and
light/dark/reduced-motion contest markers remain unchanged.

## Local association

![Local visible peers, compact group inputs and independent action feedback](assets/diagrams/local-association.svg)

With optional `group_observation`, the agent inspector and saved-brain playground
show a small **Visible same-species group** compass. Forward is up; the square
marks the selected peers' center, the hollow circle marks the nearest retained
peer and the short line shows their mean orientation. The sample-fullness text
reports the retained count divided by the configured cap, not the population.
No peers produces an empty compass. Colors follow the viewer's light/dark palette.
This chart uses sampled inputs only; replay cadence and seeks do not query living
brains. Existing recordings without the option do not gain invented group data.
See [the field contract and learned-following limits](social-learning.md#optional-local-groups-and-learned-following).

## Saved-brain playground

![Controlled three-panel playground illustration with grouped inputs, live local preview and baseline-versus-edited output comparisons](assets/viewer/playground-workspace.svg)

Read the workspace left to right: **Observation inputs → Local view → Predictions**.
Edits redraw the schematic immediately; **Run prediction** refreshes the output
comparison. The image shows a selected subset of controls and authored scores,
using the actual radar/scent SVG and output formatter. It is an interface
illustration, not evidence of learned behavior. [Open the full-size SVG](assets/viewer/playground-workspace.svg);
it follows the page's light/dark palette. The live page also supports narrower
layouts described in the [workspace guide](explainability.md#workspace-layout).

## Project header

The header uses the [project symbol](branding.md) beside readable project text.
It switches between forest/lime and pale-mint/lime with the interface theme.
The SVG is primary, with transparent PNG fallbacks; simulated day/night does
not affect header branding.

While opening a recording or selecting a run, the four sections circulate around
the fixed window and the status badge says **Loading recording…**. Manual
Next/Back or timeline seeks use **Loading frame…** while awaiting the requested
frame and its render, including linked inspection/dashboard navigation. The
symbol returns to its static form on success or error, and remains static
through continuous playback and its buffering. Cached frames need no forced
delay. Reduced-motion preferences disable the ribbon animation. See
[motion assets and behavior](branding.md#motion-policy).

## Movement memory and scent

![V7 movement summaries and four-value scent compass](assets/viewer/observation-v7.svg)

Select an animal to inspect its recorded personal movement trend and anonymous
scent bearing/strength/freshness. **Tracks & scent charts** jumps to the relevant
panels. The summary cannot reconstruct unknown intermediate positions. Its
sampled heading can differ from the current board heading.

The selected-only board overlay and **All-species heatmap** are separate from
scent. Species occupancy maps appear together in **Metrics dashboard**; the
sidebar retains the combined map. These maps count arrivals only through the
current replay step and honor backward seeks. Scent itself stays off the main
board. See [sensing details](learning/memory-and-scent.md) and
[historical grids](archive/sensory-viewer.md) for old recordings.

## Collective learning

![Selected-animal collective witness and consequence estimate charts](assets/viewer/social-learning.svg)

Optional [collective-learning inputs](social-learning.md#playback-inspection) have
two homes: **Metrics dashboard → Species collective outcomes** shows species
averages, while **Agent inspector → Collective learning** shows the selected
animal's averages. Both accumulate saved witness and consequence rates through
the current replay step, holding past samples forward without using future
samples. Unknown evidence stays distinct from zero outcomes. The specimen above
uses the actual chart renderer with illustrative cumulative inputs: witness,
general and context groups in combined mode. General and context estimates keep
separate confidence and are never blended by the viewer.

Charts update in place, pause and rewind with playback, adapt to both themes and
add no replay fields. Raw inputs and model predictions remain the original saved
values. See the linked guide for averaging, sparse-sample and seek semantics.

## Forward vision

![Four current-sight half-fields and sampled inspector radars under 150, 180, 210 and 360 degrees](assets/viewer/forward-vision.svg)

Fresh runs use `species.<name>.body.field_of_view_degrees: 150` for prey and
`210` for predators, resolved by diet. The blue board overlay
follows the selected animal's **current heading**. The sampled radar shades the
configured forward sector using its saved input heading. The 150° option
uses a narrower ±75° cone; 210° covers ±105°, including 15° behind each side.
Both appear alongside 180° and 360° in the radars. The viewer overview still displays
all world objects; the overlay identifies what the selected animal can see.
Visual targets outside the configured sector are excluded from fresh observations, while old personal
sightings can fade in memory and scent remains omnidirectional. Immediate
physical affordances and learned species knowledge are separate input sources.
See [forward-field rules](observations.md#forward-visual-field).

<a id="observation-v5"></a>
<a id="observation-v6"></a>

Older numeric/soft inspector sheets are in the
[historical sensory viewer reference](archive/sensory-viewer.md).

## Compact V7 and late consequence adjustment

![V7 compact sensory inputs and source-rendered adjustment bars](assets/viewer/observation-v7.svg)

The selected animal's saved V7 sample shows summary movement and four-value scent
bearing/strength/freshness. Scent uses a compact body-relative compass beside
strength/freshness gauges; redundant numerical-direction, motion-reliability and
explanatory text rows are omitted. Channel captions and axis/gauge labels remain
for interpretation, including multiple species/sex channels. A scent bearing does not identify a source animal or
reconstruct alternative patches. The late-policy panel uses one aligned
main-network score / consequence marker / adjusted score / prediction comparison
instead of separate unmatched charts. It replaces the duplicate final prediction chart for late models. All values are sampled at the diagnostic timestamp,
not recomputed from a later world. The base network structure excludes evidence
channels; archived local input attributions include the late branch. The first
column counts only the physical prefix (128 for the current seaside predator),
while a separate evidence → learned adjustment → action-score diagram shows
where the remaining 32 recorded values join. The observation heading reports
both widths; the full recorded-vector table remains available. Base-network
edge drawings do not depict that branch's individual parameter routes. These
controls use the existing light/dark palette and respect the loaded recording.
See [V7 definitions and compatibility](observations.md#observation-version-7).


<a id="before-adjustment-and-after-late-consequences"></a>

## Main-network scores, consequence markers and predictions

![Actual shared comparison renderer with hypothetical policy, Q and source-evidence values](assets/viewer/late-consequences.svg)

This is a static, source-rendered demonstration with hypothetical values, not a
saved experiment or evidence of learned improvement. The chart uses the same
component as the agent inspector and archived-brain explanation. Its HTML table
and action selector are reflowed into SVG for documentation; the viewer controls
remain interactive.

Each action keeps one row across **Main-net logit**, **Consequence**, **Adjusted
logit** and **Prediction**. The main-network and adjusted logits are raw scores;
only the final prediction is a probability after the recorded mask and softmax.
The signed consequence change is in logit units, not percentage points. For value
learners, **Main-net Q**, the change, **Adjusted Q** and **Final return** stay on
their real Q-value scale without softmax.

An upward triangle marks an increase, a downward triangle a decrease, and a circle
a neutral adjustment. Click a marker, or focus it and press Enter/Space, to select
that action's evidence. Masked markers remain selectable. After the evidence view
redraws, focus returns to the action selector. A highlighted summary shows whether
the highest eligible prediction changed; exploration may still choose another
action.

Select an action to inspect its saved local-witness, general species and context
confidence/harm/feeding/birth estimates. Available sources depend on the saved
contract. Zero-confidence outcomes display as unknown, not harmful. Masked
actions remain selectable so evidence is not hidden by present eligibility.
The focus persists within its inspector/explanation section while playback
advances and resets when the explained target changes. Input interventions label
the table **What-if evidence**. Tables and charts scroll within the panel on narrow screens,
and use the existing light/dark palette. Keyboard users can focus both labeled
horizontal-scroll regions, with a visible focus ring that follows the theme.
No additional replay fields are stored.

These are the evidence values for that sample, not causal contribution shares or
the cumulative outcome averages elsewhere in the inspector/dashboard. In archived
explanations, the separate archived-versus-recorded comparison remains explicitly
named so it is not confused with the same model's main-score-to-prediction route.
See [how the branch is trained](learning/consequence-pipeline.md#late-consequence-adjustment)
and [saved-brain explanation limits](explainability.md#late-consequence-explanations).

## GEP matching views

For the non-neural [General Experience Policy](gep.md), the animal inspector and
Watch window show compact scene inputs, expected returns, retained-memory sizes
and matched-case evidence. They do not draw fictional neurons or activation
routes. Scene summaries describe fuzzy abundance and overlapping roles rather
than exact individual target locations. The saved-brain playground compares
private-memory predictions after input edits; its captured action mask is held
fixed and edits do not resimulate the environment.

[The GEP flow diagram](assets/diagrams/gep-policy.svg) shows the input blocks,
private/species ownership and selective retention. It supports light/dark themes;
its boxes explain structure, not experimental performance.
