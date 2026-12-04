# Experimentation and feature decisions

[Documentation home](index.md) · [Evaluation method](evaluation.md) · [Current calibration](calibration.md) · [Release history](releases/README.md)

This is the project-wide register of experiments, prototypes and implementation
assessments: what we tried, what the evidence supports and what we kept. It covers
biological behavior, policies, observations, runtime, artifacts, viewer and project
structure. Update the existing entry when evidence changes rather than creating
another diary entry for every run. Detailed biological retirement boundaries live
in [Biological feature decisions](biological-feature-decisions.md).

The inventory describes **current source decisions and recorded historical work**.
A common/default feature is not necessarily a published package feature, and a
pending rollout is not a release. Historical release links document the original
change; this register records later supersession. Raw runs, benchmark reports,
per-seed logs and the paper workspace remain local and ignored.

## Reading the decisions

| Decision | Meaning |
| --- | --- |
| Common/default | Used by the maintained fresh-run setup or an applicable default. Explicit controls and captured legacy settings may differ. |
| Adopted implementation | A supported internal or interface improvement; it may apply only to one backend or workflow. |
| Optional | Kept for a useful configuration, supported comparison or specialized execution path. |
| Experimental / needs evidence | Feasible or implemented, but the intended benefit has not been demonstrated adequately. |
| Not adopted / rolled back | Did not meet the benefit, exactness or complexity requirement. Do not silently promote it. |
| Removal candidate | A concrete recommendation to retire implemented complexity; deletion has not happened yet. |
| Superseded | Replaced for fresh use; historical readers or compatibility paths may remain. |

**Decision and evidence are separate.** Correctness tests establish a contract,
not ecological learning. A behavioral comparison is not a speed benchmark, and a
microbenchmark is not an end-to-end speedup. Core biology can be adopted as a
modeling choice without increasing population. Missing evidence means unknown,
not failed. The tables consolidate related iterations; the rollout inventory below
preserves links to the finer implementation history.

## Biology, behavior and geography

| ID / experiment family | Evidence and limitation | Current decision / reference |
| --- | --- | --- |
| BIO-01 Independent feedback, food growth, metabolism and hunting | Foundation of the simulation; reward and energy accounting are tested. More energy or health extends opportunity but does not prove learning. | Common model; [physics](physics.md), [rewards](rewards.md). |
| BIO-02 Reproduction and inheritance | Initial single-parent copying was replaced by proximal same-species male/female pairing, mixed weights and independent child training state. | Asexual baseline superseded; paired reproduction common. [Life cycle](lifecycle.md). |
| BIO-03 Reproduction as an action, mutual consent and persistent intent | Replaced automatic nearby reproduction. Safe movement/turning can preserve an existing intent; cannot create consent. Birth still requires physical eligibility. | Common mechanism; predator radius three and mutual consent retained in recent controls. [Mating intent](mating-intent.md). |
| BIO-04 Reproductive timing, youth drive and gradual aging | Timing windows, species-owned onset variation and increasing decay model a life cycle. Youth reward/window schedules preserve brain dimensions. These are design choices, not isolated demonstrations of higher fitness. | Common fresh-run lifecycle; per-species constants and legacy behavior preserved. [Life cycle](lifecycle.md). |
| BIO-05 Eligible-mate cues, escape and bounded mate progress | Adds actionable opportunities and feedback without widening mating range. Latest controls retain lifetime progress budgeting. Multi-generation sustainability remains unresolved. | Adopted mechanisms; [mate observations](mating-observations.md), [escape and consent](escape-and-consent.md). |
| BIO-06 Adjacent male/female founder spawns and founder counts | Ten matched rolling-hills worlds: predator births 8→13 and birth-producing episodes 5→9; extinctions 10→8. No predator offspring survived to episode end in either arm. Initial proximity dissipated. Earlier population-count comparisons are scenario-dependent. | Optional spawn control, not a solution to descendant starvation. [Detailed evidence](biological-feature-decisions.md). |
| BIO-07 Predator damage reward zero / discount 0.995 | Separate ten-seed comparisons against adjacent-spawn controls: births 13→11 / 10; kills 488→486 / 467. No evidence for promotion on recruitment. Not a joint treatment. | Not adopted as calibration replacements; retain tested control settings. [Calibration](calibration.md). |
| BIO-08 Pursuit feedback plus per-cycle mating progress | Combined treatment: births 13→10, extinctions 8→9; offspring reproducing 1→2, kills 488→500. No offspring survived to the end. Components were not isolated. | Removed from both engines; retired settings/checkpoints reject explicitly, historical playback remains supported. [R1 and compatibility boundary](biological-feature-decisions.md#r1-unadopted-pursuit-and-per-cycle-mating-feedback-bundle). |
| BIO-09 Health, feeding energy, maturation and competition calibration | A ten-seed, three-arm warm-start seaside screen compared current settings, predator damage 25 and prey unprovoked aggression disabled. Of 640 prey founders per arm, 155/173/211 reached their randomized maturity; 54/56/91 were above the breeding-health threshold, energetic and dry at first maturity. Prey births were 1/0/1 and mature offspring 0/0/1. Predator births were 25/16/20; descendant parents 8/2/1. All prey went extinct in every arm. These are one-bank learning-enabled results, not general fitness estimates. | Aggression off is a scoped optional prey-maturity calibration; damage 25 is not promoted as a breeding fix. Common presets remain unchanged; [calibration scope](calibration.md#optional-prey-maturity-profile), [tradeoffs](biological-feature-decisions.md#prey-maturity-and-preserved-health). |
| BIO-10 Champion objectives: HP, food, kills, lifespan, balanced and lineage | Earlier objectives remain useful controls. Highest generation alone can reward inherited opportunity; qualified lineage adds feeding/hunting and self-sufficient offspring evidence. Predator starvation persists. | Self-sufficient lineage is the fresh default for both diets; other selectors optional. [Selection contract](strong-lineage.md), [brain archives](brain-library.md). |
| BIO-11 Whole-parent versus mixed inheritance | Earlier matched comparisons gave mixed birth, descendant and generation outcomes; no reliable overall fitness winner. This does not establish a generally supported whole-parent training selector. | Mixed inheritance retained; whole-parent experiment unpromoted. Frozen inference inheritance is a separate supported contract. [Decision detail](biological-feature-decisions.md). |
| BIO-12 Rare newborn mutation | Child-local perturbation preserves independent parents. Very rare exposure provides little power to infer fitness effects. | Supported rare birth mechanism; efficacy needs evidence. [Mutation](mutation.md). |
| BIO-13 Same-species challenge | Learned challenges support food/path contests and optional unprovoked aggression. In the matched prey-survival screen, turning off only prey aggression reduced prey competition deaths 83→8 and improved maturity reserves; prey births did not increase and predator descendant recruitment declined. | Challenges remain common; disabling unprovoked aggression retains food/path contests and predator rules. A narrower prey-survival option, not proven coexistence. [Competition](competition.md), [calibration](calibration.md#optional-prey-maturity-profile). |
| BIO-14 Terrain, rivers, highlands, valleys, coast, land bridge and vegetation | Geography adds effort, hazards, swim entry/current, visibility and resource structure. Uphill costs were adjusted; rendered hills alone do not prove restrictive physics. No single map establishes biological fidelity. | Supported configurable maps/physics, not universally beneficial treatments. [Terrain](geography.md), [physics](physics.md). |
| BIO-15 Day/night, directional visibility and top-k sensing | Sunlight affects configured sensing/effort. Water can extend sight subject to geometry. Narrow vision/top-k alter the information contract, not just rendering. Ten matched fresh-PPO seaside seeds, up to 1,500 steps, compared predator 150°/180°/210° with prey 150°: kills 152/150/154, predator births 5/6/7, predator extinction in all ten episodes per arm. The 210° paired kill difference was +0.2 versus 150° (95% bootstrap interval −2.1 to +2.6) and +0.4 versus 180° (−1.6 to +2.7); no convincing advantage. | Day/night optional; fresh fields and common presets use prey 150/predator 210 by diet, with explicit 150/180/210/360 and named comparison controls preserved. Requested adoption is a modeling choice, not demonstrated superiority; top-k configurable. [Observations](observations.md), [day/night](day-night.md). |
| BIO-16 Visual movement history and fading scent | Personal history uses sensed movement and fading last-seen confidence. Earlier anonymous species/sex scent channels were followed by blended sensing. Neither reveals hidden individual positions. | Maintained presets use V7 and blended scent with H=0; movement history stays opt-in and captured old windows remain supported. This is a requested configuration choice, not a fitness result. [Tracking](tracking.md). |
| BIO-23 Local group observations for learned following | Three matched seed chains × three episodes per arm, up to 1,500 steps; within-chain episodes are correlated. Ordinary PPO with equivalent founder predictions and zero new input columns. Prey animal-steps rose 230,736→254,161; predator animal-steps 31,428→36,398. Prey births fell 4→3, predator births rose 0→1; predators remained absent at every episode end. Prey survival improved in only two of three seed pairs. These are small learning-enabled comparisons, not proof of coordination or a general fitness gain. | Keep optional for targeted association studies. No preset/calibration promotion; [contract and controls](social-learning.md#optional-local-groups-and-learned-following), [biological decision](biological-feature-decisions.md#local-group-observations-and-learned-following). |
| BIO-17 Collective/local consequence learning and publication timing | Shared visible-outcome evidence is not shared policy weights. Continuous and episode-boundary publication serve different noise/availability tradeoffs. Survival benefit is still unproven. | Fresh general consequences/persistent totals are a requested modeling default; local witnesses and richer objectives remain optional. No demonstrated fitness gain or harm is inferred from prior opt-outs; [social learning](social-learning.md), [biological evidence limits](biological-feature-decisions.md). |
| BIO-18 Mutual mating sight and distance controls | Reciprocal current sight is a physical/observation consistency rule, not proof of higher fitness. Earlier ten-seed seaside predator-radius 3→5 controls gave births 25→32 but descendant parents 8→7, with extinction throughout. A separate ten-seed prey-radius 2→4 comparison held predator damage 7/radius 3 fixed: prey births 0→1, no mature offspring, identical mature founders 206/640 and founders with reserves/dryness 67/640; all prey went extinct. The extra birth used distance 2.83; its child starved at 324 before randomized maturity 325. Both studies used one fixed A2C/masked-PPO bank, mutual sight/consent and independent episodes. | Keep reciprocal sight common and exact legacy settings captured. Wider radii remain local controls, not adopted sustainability calibrations; common radii stay prey 2/predator 3. [Lifecycle](lifecycle.md#mutual-visual-access), [wider-prey evidence](biological-feature-decisions.md#wider-prey-mating-radius-under-low-predator-damage). |
| BIO-19 Observed-consent priority and aligned mate progress | Corrected ten-seed, four-arm comparison from one fixed A2C/masked-PPO bank: eligible/distance and consenting-only each gave 25 predator births, 8 descendant parents, 5 generation-2 episodes and 1 generation-3 episode. Aligned-only and combined each gave 18 births, 4 descendant parents, 4 generation-2 episodes and no generation-3 episode. The aligned paired birth difference averaged −0.7 per episode (exploratory 95% paired-seed bootstrap interval −1.4 to −0.1). Predator extinction was 10/10 in controls versus 9/10 with alignment; prey extinction was 10/10 throughout. Aligned arms were rerun after the forced-motion correctness fix; unaffected distance controls were reused. All 88 final-comparison births passed reciprocal-sight/radius audit. This is one starting bank, not a general efficacy result. | Both new options remain unpromoted and opt-in; defaults, presets and calibration are unchanged. Consent priority has no demonstrated benefit here. Aligned feedback is a removal candidate pending user decision, not a completed removal. [Decision and compatibility boundary](biological-feature-decisions.md#r2-optional-aligned-mate-progress). |
| BIO-21 Aquatic shore and stranding vision | Dry targets have a fresh radius-2 cap from either surface; water-to-water reach stays configured. While stranded, cap all sight at radius 2 and animal inputs to one globally nearest visible identity; legacy water-only captures remain supported. No matched survival or reproduction benefit has been evaluated for this revision. Prior GEP coastal chains used captured legacy water-only sight and do not evaluate it. | Requested modeling default for fresh aquatic species, configurable per species; efficacy needs evidence. [Sight contract](food-web.md#aquatic-visual-cells), [decision scope](biological-feature-decisions.md#aquatic-shore-and-stranding-vision). |
| BIO-20 Selective food webs and aquatic/flying habitats | Python/C++ implement directed edible edges, explicit threats, food-specific gain/feedback, habitat-aware placement/movement/birth and V8 actor-relative sensing. The four-species coastal watershed is a correctness/exploration setup. No matched ecological evaluation or general performance benefit is established. | Configurable opt-in source feature; other presets retain V7. Configured facts inform private policies without forcing attacks or escape. [Contracts](food-web.md), [workflow](tutorials/07-food-web-and-habitats.md). |
| BIO-22 Aquatic founder placement | Three matched fresh ten-episode GEP chains per arm at 1,500 steps compared existing adjacent fish pairs, water-interior pairs and independent male placement with female anchors fixed. Mean founder lifespans were 180.5 / 223.5 / 133.6 steps; births 7 / 1 / 2; all 30 episodes per arm lost their fish. Interior lifespan changes were positive in two chains, slightly negative in one; birth changes reversed across chains. Damage, vision and mating rules were fixed. | Keep current pairing; interior placement remains an ignored startup experiment with no new runtime option or default promotion. Longevity alone did not establish recruitment. [Scope and decision](biological-feature-decisions.md#aquatic-founder-placement), [calibration](calibration.md#aquatic-founder-placement). |
| BIO-24 Nearby-pair mating curriculum | Three matched training chains per arm, 30 episodes each, up to 1,500 steps: ordinary spawning versus ten mature/facing adjacent-pair episodes, ten normal-age adjacent-pair episodes, then ten ordinary episodes. Training births were prey 10→91 and predator 30→23. Sex-specific lineage champions and learned consequence tables were frozen for five matched held-out ordinary worlds per chain: zero births and extinction of both species in all fifteen evaluations per arm. Existing evaluate mode is deterministic argmax, not sampled PPO; this does not test stochastic frozen reproduction. | Local research harness only, not a shipped curriculum option or calibration promotion. More assisted births did not establish transferable dominant mating behavior. Three trained-policy clusters, not fifteen independent training replicates; [decision and limits](biological-feature-decisions.md#local-group-observations-and-learned-following). |
| BIO-25 Selected-preference competition | Current source supports exact-species shared-cell/scarce-food preference resolution, conditional both-above-threshold fights and safe passive yielding. Relative policy confidence is not calibrated biological need. Ecological efficacy has not been established; regression checks do not establish better survival. | Optional; default challenge mode and calibration unchanged. No new shared learner or replay stream; [decision flow and controls](competition.md#optional-preference-based-contests). |
| BIO-26 Age-scaled outgoing combat | Explicit juvenile growth and post-onset decline scale hunting and contest damage. In the scoped two-species seaside PPO/GEP comparison, one 200-episode chain per arm on the same seed sequence gave 34→189 episodes reaching 1,500 steps and 183→516 prey births; predator births fell 1,266→252. Only 41/200 age-combat episodes retained both species. Prior baseline aggregates remain available, but its raw directory is no longer present. | Optional mechanism; adopted **local seaside survival profile**, with no bundled-preset/global-default promotion. No frozen-policy fitness or cross-map claim. [Current calibration](calibration.md#seaside-ppo-preygep-predator-survival-profile), [decision and limits](biological-feature-decisions.md#optional-juvenile-and-senescent-combat-damage), [formula](lifecycle.md#optional-age-scaled-hunting-and-contest-damage). |

## Learners, observations and explainability

| ID / experiment family | Evidence and limitation | Current decision / reference |
| --- | --- | --- |
| LEARN-01 Algorithm expansion | DQN/DDQN, PPO/masked PPO, A2C, REINFORCE, GRPO, recurrent PPO/LSTM PPO, MAPPO, QR-DQN, TRPO and discrete SAC cover different update contracts. Support/parity tests do not rank ecological quality. | Supported algorithm choices; ordinary PPO remains available. [Policies](algorithms.md). |
| LEARN-02 Learner/depth/species pairings and matched-world evaluations | Historical campaigns examined model pairings, depths and environments. Learning-enabled opponents and changing seeds confound simple generational comparisons; single episodes are not learning curves. | No universal winner. Keep methodology and historical aggregate observations separate from defaults. [Evaluation](evaluation.md), [analysis](analysis.md). |
| LEARN-03 Observation V1–V5 | Nearest-only sensing expanded to configurable top-k; readiness/consent, body-relative coordinates and action opportunities improved representation. More cues do not by themselves establish useful behavior. | Superseded for maintained fresh presets; earlier signatures/readers remain compatible. [Observation contracts](observations.md). |
| LEARN-04 V6 soft semantic categories | Soft distance/direction memberships expanded numeric cues; this increased width rather than automatically shrinking inputs. Exact encoding optimizations preserved membership values. | Optional compatible representation; [V6 guide](observations.md). |
| LEARN-05 V7 compact observation layout | Consolidated cues, movement summaries and four-value scent reduced redundant representation. Changing layout requires a matching brain signature; old weights are not silently padded. | Current maintained preset profile, with legacy controls. [V7 layout](learning/v7-observations.md). |
| LEARN-06 General/context/both consequences | General action evidence survives current action ineligibility; contextual evidence adds relevance. Input masking does not erase learned action knowledge. | Configurable scopes, not proof that all evidence is useful. [Social learning](social-learning.md). |
| LEARN-07 Persistent species/action totals and private auxiliary prediction | Totals survive context eviction. PPO/masked PPO auxiliary heads train on the owner's rollout with consequence target inputs removed; KL rejection applies coherently. | Optional PPO-family task; other families do not silently receive unsupported heads. [Social learning](social-learning.md). |
| LEARN-08 Late learned consequence adjustment | Learner-specific integration trains final adjusted logits/Q scores, with private targets/references, recurrent evidence exclusion and TRPO's constrained parameters. Passing parity/gradient checks does not establish higher fitness. | Requested fresh V7 default across all 14 learners; explicit input mode and captured old brains preserved. [V7 guide](learning/v7-observations.md). |
| LEARN-09 Saved-brain explanation and running activations | Static checkpoint explanations cannot show a changing live animal policy. Sampled per-animal activations provide playback-time evidence; display limits avoid huge graphs. | Adopted inspector support; sampled traces are compact, not exact continuous training recordings. [Explainability](explainability.md). |
| LEARN-10 General Experience Policy and direct fuzzy scenes | Non-neural per-action matching uses bounded personal/species cases and all-visible fuzzy scene summaries. Contract/parity checks establish encoding, inference and recovery. Three matched ten-episode coastal training chains per arm found that 4× internal/geography weights improved pooled terrestrial recruitment but sharply reversed grazer gains in one chain; a 64-step return window increased pooled hunting but reduced bird recruitment and fish lifespan. All arms lost their aquatic populations. These checks do not compare GEP with neural learners or establish frozen-policy generalization. | Optional supported source policy. Retain uniform weights and a 16-step default; stronger weights remain an optional recruitment control, not a coexistence fix. See [calibration and limits](calibration.md#gep-matching-and-return-window-tuning), [GEP](gep.md), [pending rollout](releases/0.1.0.13.md). |

## Runtime, computation and data flow

| ID / experiment family | Evidence and limitation | Current decision / reference |
| --- | --- | --- |
| PERF-01 Incremental spatial lookup and observation caches | Reuse static windows, occupancy and shared phase data; invalidate on relevant movement, food and state changes. A repeated cell is not permission to reuse a stale neighborhood. | Adopted bounded reuse; [performance](performance.md). |
| PERF-02 Shared mating, birth-space, founder, contest and report work | Reused mating context, boolean birth availability, founder parameter templates, contest occupancy and shared step reporting remove duplicate work without shared animal learning. | Adopted implementations; measured scopes in [performance](performance.md). |
| PERF-03 Champion snapshots, encoding caches and copy reduction | Reuse unchanged snapshots/metadata and shared encoding while preserving ranks, private optimizer state and restore semantics. | Adopted; [performance](performance.md), [binary storage](binary-storage.md). |
| PERF-04 PPO sample preparation, masked batches and auxiliary reductions | Bounded native batches and prepared arrays reduce repeated packing/encoding. Supported learner paths retain their update and KL rules. | Adopted; [performance](performance.md). |
| PERF-05 Native arithmetic, top-k and LSTM kernels | Optional C kernels reduce hot Python loops; exact bounds/order and portable fallbacks matter. C arithmetic kernels preceded the complete C++ engine. | Supported native acceleration; [native kernels](native-kernels.md). |
| PERF-06 GRPO trial construction and independent actor inference batches | Group-private mutable state with reusable static geometry reduced collection work. Recorded component gains about 1.12×/1.07×; whole GRPO time about 4.9% lower, one mixed-recording case 0.3% slower. | Adopted bounded reuse, not a universal speed/RAM claim. [Performance](performance.md). |
| PERF-07 DQN decision batching proposal | Recorded decision timing 75.66→75.20 ms, with traced allocation 5,400→11,568 bytes. Marginal time benefit and extra allocation failed the adoption case. | Not adopted; scalar decisions retained. Distinct from successful training kernels. [Performance](performance.md). |
| PERF-08 Full FP32 brain/world arithmetic | Local recorded medians 0.1772 s FP64 versus 0.2124 s FP32: scalar conversion overhead outweighed gains. This is a scoped measurement, not a claim FP32 is inherently slower. | Rolled back. FP32 parameter storage and optional CUDA FP32 are separate decisions. [Numeric review](native-performance-review.md). |
| PERF-09 Independent tensor/model-bank training | Close gradients in 84 cases motivated longer checks. One 10,000-update FP64-compute DQN check retained identical weights/biases but had transient Adam moment differences around 2.22e-16. That is not an exact all-policy replay guarantee. | Prototype not promoted as the general learner path. Independent parameters/optimizers remain mandatory; exactness and end-to-end benefit gates remain. |
| PERF-10 Complete C++ CPU core | Expanded from PPO feasibility to all 14 built-in learners, world sensing/physics and diagnostics. Historical train comparison 15.952→7.951 s; the earlier projection path increased host RAM. | Supported opt-in engine, not a claim every Python line should move to C++. [Native engine](native-engine.md). |
| PERF-11 Thin Python scheduler and C++ artifact ownership | Compared with an already-native loop plus Python artifacts: four paired workflows improved 1.69–2.56×; host peaks 122.6–199.3→70.2–101.3 MiB. Twelve pairs matched decoded states/weights/RNG/metrics/replays with provenance normalization. | Adopted native execution boundary; small detached Python queries remain. Local ARM64 results, not Linux/GPU timings. [Performance](performance.md). |
| PERF-12 Whole-project Go/C rewrite | Discussed as alternatives; existing native arithmetic meant language choice alone could not explain whole-loop costs. | Not implemented or benchmarked. Do not record a successful rewrite that did not occur. |
| PERF-13 Intra/inter-module flow review | Shared buffers, reusable packed samples, bounded caches and reduced reporting/export projections target duplicated work. Changes still require measured scoped benefit and lifecycle invalidation. | Adopt useful measured changes; no claim optimization is complete. [Performance](performance.md). |
| PERF-14 Profiled native update, key and replay-prefix reuse | Update-local tapes/evidence staging, typed GRPO trial RNG copies and transient field-key views reduce repeated allocation/conversion; deletion retains owned keys. Binary byte reads and small shared movement/competition summaries reduce replay decoding without retaining frames. Final paired local checks matched exact states/responses. Measured benefits and the small server peak-RAM tradeoff are scoped in the authoritative comparison. | Adopted bounded mechanisms; small metrics/viewer costs did not justify more caches. [Measurements and method](performance.md#measuring-the-scoped-change), [pending rollout](releases/0.1.0.8.md). |
| PERF-15 Inference tapes, observation occupancy and habitat founder scans | Call-local rolling vectors omit unused backward tapes; observation birth checks reuse immutable occupancy; Python/native mixed-habitat placement updates a local dry-cell count. All 55 matched-backend pairs retained exact state/response evidence. Training gains were modest; founder-only gains do not describe complete startup. | Adopted mechanisms; independent review pending. Allocation probes are distinct from process RSS, which did not generally decrease. [Measurements and boundaries](performance.md#matched-backend-follow-up-measurements), [pending rollout](releases/0.1.0.10.md). |
| PERF-16 Aquatic sight constants and observation-local identity reuse | Three alternating fresh-process pairs against the prior local capability-17 implementation matched exact states/observations. Native frozen queries fell 12.5% / 7.0% / 5.0% (land/mixed/stranded); complete 160-step PPO/GEP loops fell 3.85% / 1.91%, with no process-RAM saving established. Separate two-episode capture streams matched frame/diagnostic/activation bytes for both learners; real binary/XZ CLI checks also matched decoded frames and compressed chunk bytes. Publication metadata was not compared. | Adopted bounded native projection and Python selection reuse; no new persistent cache, biology or viewer contract. [Measurements and limits](performance.md#aquatic-sight-phase-reuse), [pending rollout](releases/0.1.0.13.md). |
| PERF-17 Typed native GEP queues and action-row indices | Three alternating fresh-process pairs timed 256 training steps after 128 warm-up steps against the prior local capability-17 build. Default / doubled-founder / horizon-64 time reductions were 22.88%/21.30%/24.70%; all final checkpoint digests matched. | Adopted native runtime-only queues, direct publication, maintained action-row indices, trim-local retention and borrowed exclusion sets; Python oracle, serialized state and biology unchanged. [Measurements and memory limits](performance.md#native-gep-queues-and-action-indices), [pending rollout](releases/0.1.0.13.md). |

## CUDA experimentation

| ID / stage | Evidence and limitation | Current decision / reference |
| --- | --- | --- |
| GPU-01 Initial CUDA kernels | Complete-loop PPO 32.721→78.386 s, DQN 17.066→35.288 s and DDQN 23.370→38.820 s were slower despite exercising CUDA. Launch/transfer/packing overhead mattered. | Superseded implementation; not evidence against all GPU training. [CUDA](cuda.md). |
| GPU-02 V2 transfer, packing and batching work | DQN 16.902→10.844 s (1.559×), DDQN 23.197→11.589 s (2.002×), matched work counts. These were whole-loop samples, not kernel-only claims. | Adopted optional backend improvements; [V2 rollout](releases/0.0.2.29.md). |
| GPU-03 V3 bulk gradient conversion and resident Adam | Three matched seeds on a Kaggle T4×2 host, one GPU per process: FP64 device optimizer overall paired speedups 1.646× DQN / 2.103× DDQN. FP32 device Adam was slower than CPU Adam in these small models but used less host RAM. | Supported optimizer/precision choices; no universal GPU-Adam or FP32 winner. [V3 evidence and settings](releases/0.0.2.30.md). |
| GPU-04 Broader model and workload scaling | Policies differ in arithmetic intensity and transfer requirements. Host RSS excludes device memory; matching update counts does not prove matching trajectories. | Keep CPU default and CUDA optional. No dual-GPU scaling or unmeasured device-memory claim. [Benchmark method](cuda.md). |
| GPU-05 Native C++ session CUDA integration | Real T4 FP64 hardware gate passed for four eligible families with late on/off. Three-seed matched median CPU/CUDA speedups with late on: 1.202× PPO, 1.221× masked PPO, 1.159× DQN, 1.090× DDQN; confirmed FP32 pass 1.456×/1.432×/1.337×/1.217×. Long CPU/GPU checkpoint hashes differ. Profiling places 43–68% of CUDA loop time in learning outside dense dispatch. | Optional source implementation; CPU remains default and private learner ownership is unchanged. Exact continuation and FP32 numerical equivalence are not established. [Method, memory and priorities](native-cuda-performance.md), [implementation](releases/0.1.0.14.md). |
| GPU-06 Native launch/cache tuning | One-seed temporary variants at 128/256/512 threads and 256/512/1,024 MiB produced 16 nondefault cases matching their four default-GPU checkpoint references; 20 printed checks include four baseline self-comparisons. No cache evictions; larger-budget timing changes were marginal. 512-thread blocks slowed every learner and 256 threads regressed DQN/DDQN. | Retain 128 threads and 256 MiB. No larger-cache/block default adopted; no animal-count/minibatch crossover results supplied. [Measured decisions](native-cuda-performance.md#workspace-and-thread-block-decisions). |

| GPU-07 Contiguous native outputs and bounded pinned staging | Current dense ABI 2 writes a contiguous final-output array and reuses two pinned host buffers per workspace, retaining reduction order, synchronous copies, private learners and CPU optimizer ownership. Local host emulation/oracle checks establish bounded allocation/reuse, cleanup and state contracts, not NVIDIA speed or hardware equality. Existing T4 numbers remain the ABI-1 baseline. | Implemented source mechanism, pending real-device before/after evidence. Extra output/pinned payloads count toward the workspace budget and may increase RAM or evictions; no performance default is promoted. [Ownership and comparison](cuda.md#contiguous-outputs-and-pinned-staging), [pending rollout](releases/0.1.0.15.md). |

## Storage, capture and recovery

| ID / experiment family | Evidence and limitation | Current decision / reference |
| --- | --- | --- |
| STORE-01 Decoupled simulation and playback | Offline replay avoids running training and rendering together; streaming, initial state plus deltas and bounded chunks replace repeated full JSON worlds. | Adopted architecture; [recordings](recording.md). |
| STORE-02 Binary packing, exact narrow fields and XZ | Existing integer bounds, enums, exact FP32 round trips and shared map metadata reduce retained bytes without silently quantizing authoritative values. Legacy readers remain. | Adopted lossless production layout; [binary storage](binary-storage.md). |
| STORE-03 FP16/FP8 and narrower replay/inspector probes | World frames and inspector samples were assessed separately and together. Lossy representations do not satisfy the exact-value requirement; additional compressed savings were judged insufficient for general adoption. | Unpromoted probes; do not confuse exact bounded integer packing with lossy float storage. [Performance](performance.md). |
| STORE-04 Indexed columnar playback prototype | One 349-frame recording: baseline 736,653 bytes versus 674,663 for the all-agent variant (~8.4% less); another partition was larger. Selective reads improved, while write RSS increased. | Experimental, not the production replay format; disk-first requirement did not justify migration. [Binary storage](binary-storage.md). |
| STORE-05 Shared model pools and compact brain archives | JSON champion metadata references content-addressed binary/XZ weights. Shared encoding removes duplicate work/bytes while optimizer, RNG and replay buffers retain recovery contracts. | Adopted; [brain library](brain-library.md), [checkpoint structure](binary-storage.md). |
| STORE-06 Rolling recovery and K-step improvement-only best brains | Retention keeps configured recent best checkpoints; candidate publication requires improvement. Recovery and champion snapshots have different purposes. | Adopted configurable retention; keep all configured playbacks independently. [Artifact retention](artifact-retention.md). |
| STORE-07 Training capture profiles and last-K episode replay | Skip selected training capture, retain metrics/models, then run frozen inference for viewing. Last-K controls which episodes are recorded. This intentionally omits capture, not losslessly compresses omitted history. | Optional, full capture remains available. [Running](running.md), [retention](artifact-retention.md). |
| STORE-08 Strict best-so-far chaining and early stopping | Only improved champions replace incumbents; per-species criteria and patience prevent accidental regression/needless continuation. | Supported CLI controls; champion choice remains objective-dependent. [Brain library](brain-library.md). |

## Viewer, distribution and maintenance

| ID / family | Assessment | Decision / reference |
| --- | --- | --- |
| VIEW-01 Compact board, event markers, stable overlays and selected trails | Kills, cause-specific deaths, births and distinct contest outcome rings remain visible without resizing the grid. Active starvation markers require current positive recorded harm, not zero energy or a carried history. Cumulative resolved-contest counters use bounded read-only prefixes and mark sparse capture as a lower bound. Tracking belongs to the selected animal, not an always-on cluttered board. | Adopted viewer behavior; [visual reference](viewer-visual-reference.md). |
| VIEW-02 Temporal metrics and arbitrary-species heatmaps | Cumulative step-aware metrics and movement maps avoid static end-run summaries. All-species map and per-species dashboard views have separate roles. | Adopted; [recording/dashboard guide](recording.md). |
| VIEW-03 Themes, sunlight/shadows, resource animation and loading logo | Light/dark interface and recorded day/night are separate axes. Motion should not change simulation; reduced-motion and static playback branding remain relevant. | Adopted presentation features; [visual reference](viewer-visual-reference.md). |
| VIEW-04 Explainability and theme-aware documentation demos | Input/output and selected-agent sampled activity are more useful than huge decorative networks. Animated SVG demos replace stale recordings and must be labeled illustrative. | Adopted display approach, not proof of causal policy explanations. [Explainability](explainability.md), [visual catalog](visuals.md). |
| VIEW-05 Saved-brain input playground and bounded reuse | A private editable observation vector feeds explicit, revision-guarded archived inference; the local schematic is not a simulated world. Deferred consequence diagrams and bounded header reuse remove redundant construction/reads, with exact response checks. | Adopted read-only workflow; operation counts do not establish training speed or ecological improvement. [Playground](explainability.md#saved-brain-input-playground), [data-flow review](performance.md#saved-brain-playground-data-flow). |
| ENG-01 Namespace/package restructuring and installability | Responsibility-based `wtf` replaced `ecosystem`; bundled viewer/presets, Python 3.12 minimum, native portability and fresh-install checks define the packaging contract. | Adopted engineering work, not a learning experiment. [Package layout](package-layout.md), [installation](getting-started/index.md). |
| ENG-02 Docker, compatibility, customization and tutorials | Reproducible setup and explicit extension contracts support users; container files do not imply every image was executed. | Supported workflows; [compatibility](compatibility.md), [customization](customization.md). |
| ENG-03 GitHub Pages, Zensical, link/access audits and source graphs | Replaced fragmented documentation paths with a navigable site; graph coverage, theme assets and home reachability require checks. | Adopted documentation infrastructure; [directory](directory.md), [access map](access-map.md). |
| ENG-04 Reviewer/optimization skills, formatter and lint CI | Independent stable-diff review, useful warning fixes, reasoned narrow suppressions and build/format checks reduce regressions. Passing lint is not a runtime improvement. | Adopted maintenance workflow; [project context](project-context.md). |
| ENG-05 Git hygiene and local research artifacts | Results, exploratory presets, intermediate CSVs, caches and paper workspace remain local; maintained presets and reusable figures/docs are tracked. | Adopted policy; [artifact retention](artifact-retention.md). |
| ENG-06 Strict startup JSON and configuration preflight | Standard-library startup checks reject duplicate keys/non-finite fresh config/map text and reports configuration errors before training. Startup load/validation medians (200 iterations × three processes) increased: PPO 0.709→0.758 ms, coastal 2.290→2.404 ms, GEP 2.289→2.403 ms; startup peak RSS rose 0.05–0.56 MiB across those fixtures. Eight matched 40-step Python/native PPO/coastal CPU cases retained exact checkpoints and all 40 snapshots; measured step profiles recorded no `config`/`json_input` calls. | Adopted startup-validation boundary in package 0.1.0.16, not a speed optimization. No Pydantic dependency, training-RAM gain, GPU equivalence or artifact migration is claimed. `validate` checks fresh configurations/maps without running worlds/learners; independent review and targeted regression checks completed, including normalization of excessive startup-copy nesting errors. [Scope](configuration.md#strict-startup-configuration-validation), [CLI](running.md#configuration-preflight). |

## How to maintain this register

For each substantive experiment, update or add a stable family ID with:

1. **Question and objective:** speed, peak RAM, retained disk, survival, productive
   offspring, interpretability or maintainability; say which outcome matters.
2. **Control and intervention:** learner, depth, geometry, species count, initial
   brains, publication timing, learning/frozen mode, backend and captured settings.
   Change one factor when attributing causation; label combined treatments.
3. **Evidence:** matched seeds/repeats, episode horizon, hardware/precision,
   actual work counts, measured scope and uncertainty. Store raw provenance locally;
   retain concise aggregate evidence here and reusable measurements in Performance.
4. **Contract gates:** weights, biases, optimizer/RNG, world/reward parity, decoded
   replay/metrics, legacy restore and viewer behavior as appropriate. Normalized
   timestamps are not the same as ignoring numerical differences.
5. **Decision:** common/default, adopted, optional, experimental, unadopted,
   removal candidate or superseded; include reason and a bounded reopening test.
6. **Follow-through:** promote calibration/presets only when warranted; remove
   unjustified code through a separate change with artifact compatibility checks.
   Do not keep every failed handling indefinitely behind a flag.

Experiments alone do not require a software release. Actual implementation changes
belong in rollout notes, including fixes/optimization validation. Keep operational
guides focused on current usage; link this register for decision history. The paper
can retain richer observation history without becoming the documentation index.

## Recorded rollout coverage

The following inventory covers **every numbered rollout currently recorded in the
checkout**. Public records are linked; the local-only research record is named
without publishing its ignored contents. It supplies the detailed implementation history behind the grouped
entries above, including small fixes and support work that were not controlled
experiments. A release's status is its recorded source-history status, **not** a
claim that its hypothesis passed, that a feature remains default, or that its
version was uploaded to PyPI. Some historical raw measurements are unavailable;
those are not reconstructed or claimed as new evaluations.

Coverage: **135 numbered rollout records**, plus the unpromoted/rolled-back prototypes explicitly listed above.

| Rollout | Recorded change | Recorded status |
| --- | --- | --- |
| [0.0.0.0](releases/0.0.0.0.md) | Initial simulation and recorded playback | Committed historical record |
| [0.0.0.1](releases/0.0.0.1.md) | Randomized experiments and playback outcomes | Committed historical record |
| [0.0.0.2](releases/0.0.0.2.md) | Streamed saves and simulation efficiency | Committed historical record |
| [0.0.0.3](releases/0.0.0.3.md) | Ignore generated performance artifacts | Committed historical record |
| [0.0.0.4](releases/0.0.0.4.md) | Remove generated benchmark files from Git | Committed historical record |
| [0.0.0.5](releases/0.0.0.5.md) | Wildlife Trial Framework naming | Committed historical record |
| [0.0.0.6](releases/0.0.0.6.md) | Policy algorithms and training progress | Committed historical record |
| [0.0.0.7](releases/0.0.0.7.md) | Reproduction and inherited brains | Committed historical record |
| [0.0.0.8](releases/0.0.0.8.md) | Source formatting | Committed historical record |
| [0.0.0.9](releases/0.0.0.9.md) | Incremental spatial perception | Committed historical record |
| [0.0.0.10](releases/0.0.0.10.md) | Behavior and learning analysis | Committed historical record |
| [0.0.0.11](releases/0.0.0.11.md) | Saved champions and documentation guides | Committed historical record |
| [0.0.0.12](releases/0.0.0.12.md) | Run-local archives and CLI model selectors | Committed historical record |
| [0.0.0.13](releases/0.0.0.13.md) | Champion chaining and multiple-run playback | Committed historical record |
| [0.0.0.14](releases/0.0.0.14.md) | Compact replay storage | Committed historical record |
| [0.0.0.15](releases/0.0.0.15.md) | Species learning-rate controls | Committed historical record |
| [0.0.0.16](releases/0.0.0.16.md) | Per-step dashboard and compact checkpoints | Committed historical record |
| [0.0.0.17](releases/0.0.0.17.md) | Balanced champions and DQN lifecycle efficiency | Committed historical record |
| [0.0.0.18](releases/0.0.0.18.md) | Shared policy training efficiency | Committed historical record |
| [0.0.0.19](releases/0.0.0.19.md) | Release history and maintenance workflow | Committed documentation rollout |
| [0.0.0.20](releases/0.0.0.20.md) | Larger predator PPO and lifespan champion selection | Committed |
| [0.0.0.21](releases/0.0.0.21.md) | Recurrent, distributional and multi-agent PPO variants | Committed |
| [0.0.0.22](releases/0.0.0.22.md) | Per-animal reproduction timing windows | Committed |
| [0.0.0.23](releases/0.0.0.23.md) | Reduce repeated RL training work | Committed |
| [0.0.0.24](releases/0.0.0.24.md) | Lossless binary storage and bounded telemetry caching | Committed |
| [0.0.0.25](releases/0.0.0.25.md) | Bounded simulation caches and final-winner snapshots | Committed |
| [0.0.0.26](releases/0.0.0.26.md) | Rare sparse newborn weight mutation | Committed |
| [0.0.0.27](releases/0.0.0.27.md) | Playback server compatibility diagnostics | Committed |
| [0.0.0.28](releases/0.0.0.28.md) | Documentation playback clips | Committed |
| [0.0.0.29](releases/0.0.0.29.md) | Repository context and reusable workflows | Committed |
| [0.0.0.30](releases/0.0.0.30.md) | Paired reproduction and mixed child brains | Committed |
| [0.0.0.31](releases/0.0.0.31.md) | Species/sex champions and distinct viewer colors | Committed |
| [0.0.0.32](releases/0.0.0.32.md) | Configurable named species | Committed |
| [0.0.0.33](releases/0.0.0.33.md) | Terrain maps, rivers and elevation | Committed |
| [0.0.0.34](releases/0.0.0.34.md) | Reproduction decisions and action feedback | Committed |
| [0.0.0.35](releases/0.0.0.35.md) | Terrain energy and reproduction configuration | Committed |
| [0.0.0.36](releases/0.0.0.36.md) | Enclosed founder zones and boundary food | Committed |
| [0.0.0.37](releases/0.0.0.37.md) | Directional water sight | Committed |
| [0.0.0.38](releases/0.0.0.38.md) | Portable physics illustrations and explorer | Committed |
| [0.0.0.39](releases/0.0.0.39.md) | Full-viewer terrain recording GIFs | Committed |
| [0.0.0.40](releases/0.0.0.40.md) | Visual explanations throughout the guides | Committed |
| [0.0.0.41](releases/0.0.0.41.md) | Native-kernel and runtime-dtype assessment | Committed |
| [0.0.0.42](releases/0.0.0.42.md) | Float32 model storage and narrow binary arrays | Committed |
| [0.0.0.43](releases/0.0.0.43.md) | Optional compiled CPU learning kernels | Committed |
| [0.0.1.0](releases/0.0.1.0.md) | Second native-kernel rollout | Committed |
| [0.0.1.1](releases/0.0.1.1.md) | Landscape geography presets | Committed |
| [0.0.1.2](releases/0.0.1.2.md) | Biological lineage champion selection | Committed |
| [0.0.1.3](releases/0.0.1.3.md) | Generic feedback contract review | Committed |
| [0.0.1.4](releases/0.0.1.4.md) | Guarded promotion and mating observations | Committed |
| [0.0.1.5](releases/0.0.1.5.md) | Fewer lineage ranking allocations | Committed |
| [0.0.1.6](releases/0.0.1.6.md) | River crossing with deeper brains and predator sight | Committed |
| [0.0.1.7](releases/0.0.1.7.md) | Configurable top-k visible target inputs | Committed |
| [0.0.1.8](releases/0.0.1.8.md) | Best-so-far promotion and compact champion weights | Committed |
| [0.0.1.9](releases/0.0.1.9.md) | Stop training on selected champion plateaus | Committed |
| [0.0.1.10](releases/0.0.1.10.md) | Visual observations and agent prediction graphs | Committed |
| [0.0.1.11](releases/0.0.1.11.md) | Recent-feature visual documentation | Committed |
| [0.0.1.12](releases/0.0.1.12.md) | Export and inspector work reuse | Committed |
| [0.0.1.13](releases/0.0.1.13.md) | Mandatory developer formatting | Committed |
| [0.0.1.14](releases/0.0.1.14.md) | Repository-wide source formatting | Committed |
| [0.0.1.15](releases/0.0.1.15.md) | Playback data-structure block diagrams | Committed |
| [0.0.1.16](releases/0.0.1.16.md) | Selective structural documentation | Committed |
| [0.0.1.17](releases/0.0.1.17.md) | Nature Machine Intelligence paper and explanatory figures | Committed |
| `0.0.1.18` (local-only research record) | Offline measurement and analysis utilities | Pending |
| [0.0.1.19](releases/0.0.1.19.md) | Proximal mating intent and failure diagnostics | Committed |
| [0.0.1.20](releases/0.0.1.20.md) | Learned escape and observable mating consent | Committed |
| [0.0.1.21](releases/0.0.1.21.md) | Generated-file tracking hygiene | Committed |
| [0.0.1.22](releases/0.0.1.22.md) | Consolidated masked-PPO calibration | Committed |
| [0.0.1.23](releases/0.0.1.23.md) | Shared mating phase data and short-circuit birth checks | Committed |
| [0.0.1.24](releases/0.0.1.24.md) | Founder templates and shared step reporting | Committed |
| [0.0.1.25](releases/0.0.1.25.md) | Animal brain activity and archived explanations | Committed |
| [0.0.1.26](releases/0.0.1.26.md) | Day–night physics and replay lighting | Committed |
| [0.0.1.27](releases/0.0.1.27.md) | Viewer themes and brighter daylight | Committed |
| [0.0.1.28](releases/0.0.1.28.md) | Shared lighting work and native cycle metabolism | Committed |
| [0.0.1.29](releases/0.0.1.29.md) | Docker workflows, compatibility policy and tutorial | Committed |
| [0.0.1.30](releases/0.0.1.30.md) | Installable Python distributions and Ubuntu checks | Committed |
| [0.0.1.31](releases/0.0.1.31.md) | Python 3.12 minimum and native reduction port | Committed |
| [0.0.1.32](releases/0.0.1.32.md) | Theme-aware inspector and replay previews; TestPyPI preparation | Committed |
| [0.0.2.0](releases/0.0.2.0.md) | WTF namespace and responsibility-based package layout | Committed; published to PyPI |
| [0.0.2.1](releases/0.0.2.1.md) | Opt-in same-species challenge contests | Committed |
| [0.0.2.2](releases/0.0.2.2.md) | Champion and competition reuse | Committed |
| [0.0.2.3](releases/0.0.2.3.md) | Native top-k perception | Committed |
| [0.0.2.4](releases/0.0.2.4.md) | GRPO trial reuse and independent actor batches | Committed |
| [0.0.2.5](releases/0.0.2.5.md) | Shared wheel and source-archive asset collection | Committed |
| [0.0.2.6](releases/0.0.2.6.md) | Stable board event overlays | Committed |
| [0.0.2.7](releases/0.0.2.7.md) | Optional visual movement memory and anonymous scent | Committed |
| [0.0.2.8](releases/0.0.2.8.md) | Bounded best-brain saves and native masked-PPO batches | Committed |
| [0.0.2.9](releases/0.0.2.9.md) | Training capture profiles and frozen inference | Committed |
| [0.0.2.10](releases/0.0.2.10.md) | Record only the final scheduled episodes | Committed |
| [0.0.2.11](releases/0.0.2.11.md) | Modern ordinary-PPO preset | Committed |
| [0.0.2.12](releases/0.0.2.12.md) | Checkpoint and PPO preparation reuse | Committed |
| [0.0.2.13](releases/0.0.2.13.md) | Discrete SAC, TRPO and LSTM PPO | Committed |
| [0.0.2.14](releases/0.0.2.14.md) | Native LSTM forward and backward | Committed |
| [0.0.2.15](releases/0.0.2.15.md) | Bundled LSTM PPO preset | Committed |
| [0.0.2.16](releases/0.0.2.16.md) | Environment-object and feeding visuals | Committed |
| [0.0.2.17](releases/0.0.2.17.md) | Additional geography presets | Committed |
| [0.0.2.18](releases/0.0.2.18.md) | Collective sensing and persistent consequence learning | Committed |
| [0.0.2.19](releases/0.0.2.19.md) | Episode publication and independent review workflow | Committed |
| [0.0.2.20](releases/0.0.2.20.md) | Clean-environment Python quality checks | Committed |
| [0.0.2.21](releases/0.0.2.21.md) | Configurable adjacent founder pairs | Committed |
| [0.0.2.22](releases/0.0.2.22.md) | Multilayer scalar DQN and DDQN | Committed |
| [0.0.2.23](releases/0.0.2.23.md) | Native scalar updates and shared sensory work | Committed |
| [0.0.2.24](releases/0.0.2.24.md) | Cumulative collective outcome views | Committed |
| [0.0.2.25](releases/0.0.2.25.md) | General consequence knowledge with learned relevance | Committed |
| [0.0.2.26](releases/0.0.2.26.md) | Combined general and context consequence inputs | Committed |
| [0.0.2.27](releases/0.0.2.27.md) | Species heatmaps and aligned consequence charts | Committed |
| [0.0.2.28](releases/0.0.2.28.md) | Experimental CUDA dense training backend | Committed |
| [0.0.2.29](releases/0.0.2.29.md) | CUDA training batches, compact gradients and optional FP32 | Committed |
| [0.0.2.30](releases/0.0.2.30.md) | Bulk gradient conversion and resident DQN optimizers | Committed |
| [0.0.2.31](releases/0.0.2.31.md) | Land-bridge environment | Committed |
| [0.0.2.32](releases/0.0.2.32.md) | Durable collective evidence and private PPO outcome prediction | Pending |
| [0.0.2.33](releases/0.0.2.33.md) | Heading-relative forward vision | Pending |
| [0.0.2.34](releases/0.0.2.34.md) | Body-relative observation V5 | Pending |
| [0.0.2.35](releases/0.0.2.35.md) | Soft semantic observation V6 | Pending |
| [0.0.3.0](releases/0.0.3.0.md) | Exact V6 allocation and training optimization | Pending |
| [0.0.3.1](releases/0.0.3.1.md) | Compact V7 and late consequence decisions | Pending |
| [0.0.3.2](releases/0.0.3.2.md) | Native late-adapter PPO batching | Pending |
| [0.0.3.3](releases/0.0.3.3.md) | Compact data flow and native auxiliary batching | Pending |
| [0.0.3.4](releases/0.0.3.4.md) | V7 sensory defaults across maintained presets | Pending |
| [0.1.0.0](releases/0.1.0.0.md) | Native C++ core and Python queries | Committed |
| [0.1.0.1](releases/0.1.0.1.md) | Common species lifecycle and feature-aware analysis | Committed |
| [0.1.0.2](releases/0.1.0.2.md) | Viewer fixes | Committed |
| [0.1.0.3](releases/0.1.0.3.md) | Reciprocal current sight for mating | Committed |
| [0.1.0.4](releases/0.1.0.4.md) | Optional consent-priority and aligned mate seeking | Committed |
| [0.1.0.5](releases/0.1.0.5.md) | Fresh consequence and sensing defaults | Committed |
| [0.1.0.6](releases/0.1.0.6.md) | Default late V7 routing and learner-specific final-output integration | Committed |
| [0.1.0.7](releases/0.1.0.7.md) | Saved-brain input playground, live local preview and responsive inspection workspace | Pending |
| [0.1.0.8](releases/0.1.0.8.md) | Bounded native learner workspaces, typed GRPO trial RNGs and shared replay aggregates | Pending |
| [0.1.0.9](releases/0.1.0.9.md) | Selective food webs, shared-grid aquatic/flying habitats and opt-in V8 coastal setup | Pending implementation record |
| [0.1.0.10](releases/0.1.0.10.md) | Rolling-buffer native inference, shared observation occupancy and incremental habitat founder counts | Pending |
| [0.1.0.11](releases/0.1.0.11.md) | Compact board/fullscreen, bounded 4K and frame-loading feedback | Committed (`1f87c57`) |
| [0.1.0.12](releases/0.1.0.12.md) | Separate aquatic resource growth, capacity, quantity and appearance | Pending |
| [0.1.0.13](releases/0.1.0.13.md) | Non-neural General Experience Policy, configurable fuzzy scenes and selective personal/species memory | Pending |
| [0.1.0.14](releases/0.1.0.14.md) | Optional CUDA dense minibatches inside the C++ session, with CPU-owned late adapters/objectives/optimizer and explicit hardware-evidence boundaries | Committed (`7d41666`) |
| [0.1.0.15](releases/0.1.0.15.md) | Contiguous CUDA outputs, bounded reusable pinned staging and exact-state library comparison | Committed (`8602f68`) |
| [0.1.0.16](releases/0.1.0.16.md) | Selected-animal follow camera with central dead zone; current package published as 0.1.0.16 | Committed (`4a767b7`); package published |
| [0.1.0.17](releases/0.1.0.17.md) | Optional visible local group inputs, independent learned following and inspector compass | Pending |
| [0.1.0.18](releases/0.1.0.18.md) | Optional selected-preference cell/food contests and safe yielding | Pending |
| [0.1.0.19](releases/0.1.0.19.md) | Optional age-scaled hunting/competition damage and independent combat maturity | Pending |
