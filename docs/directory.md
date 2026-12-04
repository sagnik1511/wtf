# Complete documentation directory

[Documentation home](index.md) · [All visuals](visuals.md) · [Homepage click paths](access-map.md) · [Visual guide](visual-guide.md)

Use this directory to find every maintained guide without guessing a page name.
The navigation uses the same subject groups. Topic sections below also link
straight to frequently inspected visuals. This site documents the package;
training and the replay viewer run locally.

## Section landing pages

Each navigation group opens its own page. Click the section name to open its
landing page; use the adjacent arrow to expand or collapse its child links on
narrow screens. The top tabs open the same section pages.

| Section | Start here |
| --- | --- |
| Get started | [Installation and first experiment](getting-started/index.md) |
| Worlds and species | [Configuration, maps and animals](worlds/index.md) |
| Learning and behavior | [Inputs, learners, feedback and inheritance](learning/index.md) |
| Viewer and storage | [Viewer and artifact overview](viewer/index.md) |
| Playback and inspection | [Recording, board pieces, inspector and metrics](viewer/playback/index.md) |
| Stored artifacts | [Replay, weights, checkpoints and restoration](viewer/storage/index.md) |
| Development | [Architecture, extensions and checks](contributing/index.md) |
| Reference | [Definitions, commands, visuals and history](reference/index.md) |

## Jump to a feature or visual

| Looking for | Open |
| --- | --- |
| Animal pointers, sex colors, food and birth/kill/death symbols | [Board-piece legend](viewer-visual-reference.md#animals-resources-and-event-markers) |
| Movement, water, current, height and visible area | [Physics explorer](physics.md), [terrain/sight specimens](viewer-visual-reference.md#terrain-and-current-sight) |
| Environment maps in motion | [Terrain playback gallery](geography.md#recorded-terrain-previews) |
| Sunlight, time dial and interface themes | [Day–night rules](day-night.md), [theme comparison](viewer-visual-reference.md#interface-themes) |
| Selected animal's observation circle and predictions | [Agent inspector](recording.md#visual-agent-inspector), [brain activity](explainability.md#recorded-animal-activations) |
| Population, health, births/deaths and action trends over time | [Metrics dashboard](recording.md#per-step-species-dashboard) |
| Archived weights, inputs, activations and explanation routes | [Saved-brain comparison](explainability.md#archived-comparison) |
| Change several saved-brain inputs and compare predictions | [Input playground](explainability.md#saved-brain-input-playground) |
| Replay files, model weights, optimizer, RNG and buffers | [Replay/artifact map](replay-data-structures.md), [checkpoint structures](checkpoint-data-structures.md) |
| Any configurable field or supported command | [Field definitions](configuration-reference.md), [CLI reference](command-reference.md) |
| Add a policy, species, map or action | [Customization handbook](customization.md), [contributor context](project-context.md) |

## Get started

| Guide | What it covers |
| --- | --- |
| [Installation](installation.md) | Dependencies, installation commands and the first viewer launch. |
| [Linux and Ubuntu](linux.md) | Ubuntu/Linux requirements, native builds and platform checks. |
| [Docker](docker.md) | Container build and launch instructions, ports and persistent output. |
| [Run and resume](running.md) | CLI runs, seeds, recording, resuming and early stopping. |
| [Complete tutorial](tutorial.md) | Entry point for the complete Python experiment walkthrough. |
| [Tutorial 1: Configure](tutorials/01-configuration.md) | Choose and validate an environment before running. |
| [Tutorial 2: Run and analyze](tutorials/02-run-record-analyze.md) | Run a complete experiment and inspect saved metrics. |
| [Tutorial 3: Restore and view](tutorials/03-restore-and-view.md) | Restore checkpoints, initialize champions and open playback. |
| [Tutorial 4: Training and inference](tutorials/04-training-and-inference.md) | Recording profiles, recovery artifacts, saved brains and fresh frozen-policy playback. |
| [Tutorial 5: Compare saved policies](tutorials/05-compare-saved-policies.md) | Complete matched-seed bank comparison with paired endpoint metrics. |
| [Tutorial 6: Senses and learning](tutorials/06-sensing-and-learning.md) | Complete local JSON profiles, commands, inspection and compatibility. |
| [Tutorial 7: Food webs and habitats](tutorials/07-food-web-and-habitats.md) | Run and customize a four-species coastal watershed with V8 relationship sensing. |
| [Python example](examples.md) | Runnable Python example and its output contract. |

## Worlds and species

| Guide | What it covers |
| --- | --- |
| [Customization handbook](customization.md) | Choose JSON, CLI, viewer preferences or source extensions for a change. |
| [Environment configuration](configuration.md) | World/species settings, action sets and reproduction controls. |
| [Same-species competition](competition.md) | Optional challenge action, food priority, displacement and rewards. |
| [Life cycle and reproduction](lifecycle.md) | Per-species aging, youth drive, persistent consent and legacy compatibility. |
| [Species](species.md) | Add named species and configure body, brain and sex colors. |
| [Food webs and habitats](food-web.md) | Directed feeding/threat rules, food values, land/aquatic/flying physics and opt-in V8 observations. |
| [Geography and maps](geography.md) | Map presets, editable geography, currents and terrain playback clips. |
| [Movement and visibility](physics.md) | Interactive explorer and illustrated movement, swimming, sight and mating cases. |
| [Day and night](day-night.md) | Optional sunlight, sight/cost modifiers, dial and playback lighting. |
| [Current calibration](calibration.md) | Current supported tuning guidance, objectives and tradeoffs. |

## Learning and behavior

[Biological evidence registry](biological-evidence.md) distinguishes research support,
modeling approximations and simulation outcomes; its [primary-paper ledger](biological-references.md)
records citation scope and verification limits.

| Guide | What it covers |
| --- | --- |
| [Sensing and consequence handbook](learning/features.md) | Full decision path, feature defaults and independent/shared ownership. |
| [V7 layout and examples](learning/v7-observations.md) | Exact numerical blocks, offsets and action contracts. |
| [Personal memory and scent](learning/memory-and-scent.md) | Worked temporal and scent-mixture examples, reachability and information limits. |
| [Consequence learning pipeline](learning/consequence-pipeline.md) | Witnesses, outcome windows, publication, auxiliary/late models and playback. |
| [Algorithms and networks](algorithms.md) | Available learning rules, private controllers and network depth. |
| [GEP — General Experience Policy](gep.md) | Non-neural fuzzy scenes, configurable matching and selective personal/species memory. |
| [SAC, TRPO and LSTM PPO](additional-policies.md) | Generic learners, complete JSON templates, lifecycle and viewer contracts. |
| [Advanced algorithms](advanced-algorithms.md) | Recurrent PPO, QR-DQN, masked PPO and multi-agent PPO contracts. |
| [Brain inputs and observations](observations.md) | Input ordering, top-k target slots and visibility versus observations. |
| [Collective learning](social-learning.md) | Optional pooled same-species observations, retained consequence models, independent policies and playback charts. |
| [Movement memory and scent](tracking.md) | Optional observed movement history, fading anonymous trails, model contracts and inspector plots. |
| [Rewards and costs](rewards.md) | Physical energy costs, successful actions and failed-action feedback. |
| [Feedback contracts](feedback-review.md) | Generic reward contracts and algorithm/environment boundaries. |
| [Mating observations](mating-observations.md) | Maturity/readiness inputs, eligibility and model compatibility. |
| [Mating intent](mating-intent.md) | Mutual consent windows and failed mating reasons. |
| [Escape and consent](escape-and-consent.md) | Learned escape actions and observable nearby mating intent. |
| [Mutation](mutation.md) | Rare newborn-only weight perturbations and inheritance. |
| [Champions and inheritance](brain-library.md) | Champion criteria, species/sex archives, lineage and warm starts. |
| [Behavior analysis](analysis.md) | Behavior metrics, outcomes and limits of learning claims. |
| [Experimentation decisions](experimentation.md) | Outcomes and adoption decisions across biology, learning, performance, storage, viewer and restructuring; complete rollout inventory. |
| [Evaluation](evaluation.md) | Matched-seed comparisons and evaluation methodology. |
| [Biological feature decisions](biological-feature-decisions.md) | Unsuccessful, limited and unproven additions; disable/retirement decisions and evidence requirements. |

## Viewer and storage

| Guide | What it covers |
| --- | --- |
| [Playback controls and metrics](recording.md) | Play/seek controls, selected animals, metrics dashboard and recording options. |
| [Board objects and viewer guide](viewer-visual-reference.md) | Animal pointers, food, obstacles, events, sight overlays, themes and chart specimens. |
| [Agent inspector and brain explanations](explainability.md) | Selected-animal inputs/outputs/activations and saved-brain comparisons. |
| [Replay files and data structures](replay-data-structures.md) | Artifact tree, chunk records, frame deltas and champion weight records. |
| [Checkpoint state and restoration](checkpoint-data-structures.md) | World, optimizer, RNG and replay-buffer state with restore/access diagrams. |
| [Artifact retention](artifact-retention.md) | Recovery rotation, recent best-brain milestones, shared metadata and encoding-cache ownership. |
| [Binary formats and compression](binary-storage.md) | Typed binary layouts, compression, deduplication and legacy readers. |

## Development

| Guide | What it covers |
| --- | --- |
| [Package layout and import migration](package-layout.md) | Public API, subpackage ownership and the complete old-to-new import map. |
| [Architecture](architecture.md) | Python/JavaScript ownership, simulation phases and runtime data flow. |
| [Development and testing](development.md) | Development setup, test suites and mandatory source formatting. |
| [Add policy models](extending-policies.md) | Implement and integrate a new learning algorithm. |
| [Add geography and actions](extending-worlds-and-actions.md) | Add geography, physical rules, actions and observation contracts. |
| [Package builds](packaging.md) | Wheel/sdist resources, isolated installation and release checks. |
| [GRPO trials and actor batches](training-workflow-performance.md) | Construction/inference ownership, matched benchmarks and fallback limits. |
| [Experimental CUDA](cuda.md) | Linux/Colab build, per-learner boundaries and full-loop benchmarking. |
| [Native CUDA measurements](native-cuda-performance.md) | Matched T4 throughput, numerical scope, RAM/VRAM, profiling and launch/cache decisions. |
| [Performance](performance.md) | Shared work, bounded caches, allocation reductions and invalidation. |
| [Native C++ engine](native-engine.md) | Native episode ownership, Python queries, build/selection and compatibility limits. |
| [Native kernels](native-kernels.md) | Optional native learning kernels and portable fallback behavior. |
| [Native top-k perception](native-top-k.md) | Exact selector behavior, cache ownership and matched benchmarks. |
| [Extended native kernels](native-kernels-v2.md) | Additional compiled paths and equivalence boundaries. |
| [Native performance review](native-performance-review.md) | Kernel coverage, numeric types and measured performance tradeoffs. |
| [Contributor context](project-context.md) | Contributor/agent context and implementation boundaries. |
| [Source call and caller graphs](source-graphs.md) | Generated Python, JavaScript and native source reference. |
| [Documentation website](documentation-site.md) | Zensical publication, link/theme handling and Pages maintenance. |

## Reference

| Guide | What it covers |
| --- | --- |
| [All visuals](visuals.md) | Every tracked public visual, theme variant, fallback and runtime branding copy. |
| [Homepage click paths](access-map.md) | Verified click sequences from Home to every guide and visual file. |
| [Visual assets and sources](assets/README.md) | Catalog of tracked visual assets, source provenance and regeneration guides. |
| [Configuration fields](configuration-reference.md) | Complete generated schema definitions, types, ranges and defaults. |
| [Command reference](command-reference.md) | Simulator, viewer/server and analyzer flags. |
| [Compatibility policy](compatibility.md) | Replay, brain and checkpoint version/runtime compatibility. |
| [Visual guide](visual-guide.md) | Question-to-figure index and visual/theme authoring rules. |
| [Project identity](branding.md) | SVG/PNG logos, placement, light/dark variants and motion policy. |
| [Release history](releases/README.md) | Implementation history and versioned release records. |

## Supporting catalogs and history

These pages are maintained alongside the guides they support; each catalog
links its figures and source/export instructions. Historical release entries
are indexed by the release hub rather than repeated in the sidebar.

| Catalog | Contents |
| --- | --- |
| [Viewer specimens](assets/viewer/README.md) | Board objects, terrain, lighting, themes, workspace and brain views |
| [Inspector illustration](assets/inspector/README.md) | Current sight versus sampled observations/predictions |
| [Physics assets](assets/physics/README.md) | Interactive explorer and controlled physics SVG cases |
| [Map diagrams](assets/geography/README.md) | Vector geography from maintained map definitions |
| [Terrain playback exports](assets/terrains/README.md) | Animated vector demonstrations and regeneration instructions |
| [Flow diagrams](assets/diagrams/README.md) | Architecture, learning, inheritance, recording and maintenance flows |
| [Runtime structures](assets/structures/README.md) | Input vectors, lineage, caches, activations and explanations |
| [Storage structures](assets/storage/README.md) | Replay, model-weight and checkpoint blocks |
| [Release history](releases/README.md) | Existing versioned implementation notes and the authoring template |

Research observations, local experiments, results and the paper workspace are
excluded from the published documentation.


## Historical contracts

Primary guides describe current behavior. Older feature contracts remain here
for saved artifacts or deliberate historical comparisons.

| Guide | What it preserves |
| --- | --- |
| [Historical feature contracts](archive/index.md) | Current-versus-archived boundaries and captured settings. |
| [Older observation layouts](archive/observation-layouts.md) | V1–V6 numeric/soft layouts and comparisons. |
| [Older sensory viewer sheets](archive/sensory-viewer.md) | Earlier grids, lag traces and inspector layouts. |
| [Earlier mating inputs](archive/mating-inputs-v3.md) | V3 blocks and earlier meandering setup. |
| [Earlier feedback audit](archive/feedback-audit.md) | Original audit scope and checks. |
| [Published installation snapshot](archive/published-installation.md) | Tested older package instructions, separate from current source. |

- [Self-sufficient lineage](strong-lineage.md): predator-default champion qualification, productive offspring, fallback and legacy configuration.
