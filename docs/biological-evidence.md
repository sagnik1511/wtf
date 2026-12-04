# Biological evidence registry

[Documentation home](index.md) · [World mechanics](physics.md) · [Feature decisions](biological-feature-decisions.md) · [Primary papers](biological-references.md)

**Audit date: 4 December 2026. Scope: implemented biological and behavioral
mechanisms in the current checkout, including optional and legacy contracts.**
This is a source-to-literature audit, not a biological validation of the simulator.
No runtime behavior, preset, model, reward or artifact format changed in this audit.

The mechanisms have different levels of biological support. Papers can motivate
an effect without validating its implementation, constants or usefulness in WTF.
A passing test establishes software correctness; a longer simulated lifespan
establishes neither biological realism nor improved learned behavior.

## How to read the tags

Every row has three independent assessments. Tags apply to the stated claim,
not automatically to the entire feature or every species.

| Axis | Tags and meaning |
| --- | --- |
| Biological basis | **EMPIRICAL**: original observations/experiments support the limited mechanism in the cited taxa. **THEORY**: original mathematical/computational biology, not an animal experiment. **INDIRECT**: related evidence motivates an analogy but does not test this mechanism. **ENGINEERING**: computational rule with no direct biological support verified here. |
| Implementation | **STYLIZED**: deliberate simplification. **TAXON-DEPENDENT**: cannot generalize across all animals. **ENCODING**: information representation, not a measured sensory/neural code. **OMISSION**: relevant biological process absent. All current numerical schedules/thresholds are **UNFITTED** unless a future entry explicitly documents empirical estimation. |
| WTF simulation evidence | **CONTRACT**: implemented contract identified in the linked guide/source inventory; not a new efficacy test. **SCOPED**: existing local evaluation supports a limited recommendation. **MIXED**: existing comparisons do not establish the desired broader outcome. **UNISOLATED**: no isolated efficacy result is established by the linked material. **RETIRED**: no longer an active implementation. |

**UNFITTED applies to every row below**, including rows tagged EMPIRICAL.
Cells, steps, health, energy, reward and neural probabilities have no universal
conversion to metres, seconds, physiological reserves or motivation. “No direct
support verified” means this audit found no source supporting the exact rule;
it is not evidence that no relevant research exists.

Read each row as: biological motivation → implemented approximation → what the
existing simulation evidence can establish. Full citations, inspected access
levels and support limits are in the [primary-paper ledger](biological-references.md).

## Feeding, resources and body budgets

| ID / mechanism and implementation guide | Biological basis | Approximation and limits | WTF evidence |
| --- | --- | --- | --- |
| <a id="be-01"></a>BE-01 — [Hunger, energy use and feeding decisions](rewards.md) | **EMPIRICAL**, [P01](biological-references.md#p01): food-reward variability changes choices in yellow-eyed juncos. | **STYLIZED**: scalar reserves and fixed action costs are not a metabolic model; the paper does not validate our hunger formula, kill energy or starvation damage. | **CONTRACT; UNISOLATED** for the exact budget. |
| <a id="be-02"></a>BE-02 — [Selective diets, omnivory and food-specific values](food-web.md) | **INDIRECT**, P01 supports food-outcome-sensitive choice, not a particular food web. No direct support verified for these configured species relationships. | **STYLIZED; TAXON-DEPENDENT**: permission lists, threat lists and reward multipliers are designer-supplied; rewards are not measured palatability or nutrient composition. | **CONTRACT; UNISOLATED** for each configured diet. |
| <a id="be-03"></a>BE-03 — [Renewable land and water resources](configuration.md) | **ENGINEERING** for the implemented growth law. | **STYLIZED**: per-cell growth, caps, initial quantities and separate water resources omit plant demography, nutrients and seasonality. No paper fit for these constants. | **CONTRACT; UNISOLATED** for resource realism. |
| <a id="be-04"></a>BE-04 — [Attack, kill and immediate feeding](food-web.md) | **INDIRECT**, [P02](biological-references.md#p02), [P03](biological-references.md#p03): measured wolf hunting performance varies with development/age. | **STYLIZED; TAXON-DEPENDENT**: discrete damage and immediate kill energy omit pursuit biomechanics, handling time, carcasses and digestion. | **CONTRACT**; damage recommendations are [scoped calibration](calibration.md), not empirical calibration. |
| <a id="be-05"></a>BE-05 — [Health, injury, starvation and death](physics.md) | **ENGINEERING** for the scalar injury/death equations. | **STYLIZED; OMISSION**: health and energy are separate budgets; feeding does not generally repair injury. Permanent injury and zero-health death are rules, not a wound-repair model. | **CONTRACT**; [lifecycle limitations](lifecycle.md) constrain reproductive recovery. |
| <a id="be-06"></a>BE-06 — [Population and generation dynamics](analysis.md) | **EMPIRICAL**, [P04](biological-references.md#p04): rotifer–algal experiments demonstrate eco-evolutionary feedback. | **STYLIZED** indirect analogy for WTF: grid populations, learned-weight inheritance and hard population caps differ from that biological system. Oscillation or persistence alone does not establish adaptation. | **MIXED**; use [matched evaluation](evaluation.md) and productive descendants, not births alone. |

## Age, reproduction and inheritance

| ID / mechanism and implementation guide | Biological basis | Approximation and limits | WTF evidence |
| --- | --- | --- | --- |
| <a id="be-07"></a>BE-07 — [Senescence without a maximum-age cutoff](lifecycle.md) | **EMPIRICAL**, P03; [P05](biological-references.md#p05) documents diverse age trajectories across taxa. | **STYLIZED; TAXON-DEPENDENT**: increasing health loss after a private onset is not a universal mortality law. Uniform onset jitter and stepwise linear damage were not fitted to those data. | **CONTRACT; UNISOLATED** for the health-decay schedule. |
| <a id="be-08"></a>BE-08 — [Juvenile growth and senescent combat](lifecycle.md#optional-age-scaled-hunting-and-contest-damage) | **EMPIRICAL** for developmental/age effects in wolf hunting, P02/P03; **INDIRECT** for same-species contest damage. | **STYLIZED; TAXON-DEPENDENT**: linear juvenile damage-growth factor × floored senescent factor is not measured body growth. Combat maturity is independently configured, not inferred from reproductive age. | **SCOPED** [local survival profile](calibration.md#seaside-ppo-preygep-predator-survival-profile); **UNISOLATED** youth versus old-age effects. |
| <a id="be-09"></a>BE-09 — [Maturity, reserves and reproductive costs](mating-intent.md) | **INDIRECT**, [P06](biological-references.md#p06): early fecundity and later maternal performance are related in red deer. | **STYLIZED; TAXON-DEPENDENT**: hard age/health/energy gates, cooldowns and immediate parent costs are not validated endocrine, gestation or recovery models. | **CONTRACT**; [calibration](calibration.md) targets outcomes, not physiological fit. |
| <a id="be-10"></a>BE-10 — [Same-species male/female pairing](species.md) | **INDIRECT**, [P07](biological-references.md#p07) concerns mate choice in a sexually reproducing bird. | **STYLIZED; TAXON-DEPENDENT**: two labels and same-species pairing define this simulator's scope; they exclude asexuality, hermaphroditism and other mating systems. No claim that all animals follow these rules. | **CONTRACT; UNISOLATED** for ecological effects. |
| <a id="be-11"></a>BE-11 — [Proximity, mutual visibility and mutual consent](mating-intent.md) | **INDIRECT**, P07 supports mate choice, not universal visual mutual choice. | **STYLIZED; TAXON-DEPENDENT**: radius, reciprocal current sight, path/birth-space checks and overlapping reproduce intents are engineering gates. Scent-mediated or nonvisual mating is not modeled. | **MIXED** [encounter-range decisions](biological-feature-decisions.md#keep-optional-narrower-benefits); extra births did not establish recruitment. |
| <a id="be-12"></a>BE-12 — [Youth drive and persistent intent](lifecycle.md) | **INDIRECT**, P06 supports age variation in reproductive performance; no direct source verified for this motivation schedule. | **STYLIZED**: age-scaled birth reward and consent duration are shaping controls, not hormones or knowledge of species survival. Safe motion/turning preserves a choice rather than forcing reproduction. | **CONTRACT; UNISOLATED** for this bundle's efficacy. |
| <a id="be-13"></a>BE-13 — [Eligible-mate cues and approach feedback](mating-observations.md) | **INDIRECT**, P07: choice depends on information about mates. | **ENCODING; STYLIZED**: readiness cues and progress rewards expose simulator-defined opportunities. Exact eligibility metadata is more explicit than real sensory access. | **MIXED** [feature decisions](biological-feature-decisions.md); do not present extra shaping as established mating success. |
| <a id="be-14"></a>BE-14 — [Adjacent founder pairs and curriculum starts](species.md#adjacent-founder-pairs) | **ENGINEERING** experimental intervention. | **STYLIZED**: the adjacent-pair spawn option arranges encounters; staged curriculum starts were a local research harness, not a shipped curriculum mode. Neither is a natural distribution or an inherited instinct. | **SCOPED** for encounters; **MIXED** for transfer and descendant persistence, [decision register](biological-feature-decisions.md#local-group-observations-and-learned-following). |
| <a id="be-15"></a>BE-15 — [Immediate newborns with initial health/energy](lifecycle.md) | **ENGINEERING** for the birth rule. | **OMISSION; STYLIZED**: no gestation, egg stage, dependent juvenile feeding or parental care; age starts at zero but birth is not a full developmental model. | **CONTRACT; UNISOLATED** for realism. |
| <a id="be-16"></a>BE-16 — [Mixing learned parent brains](brain-library.md) | **ENGINEERING**, evolutionary-computation analogy. | **STYLIZED**: inheriting acquired neural parameters or GEP cases is not genetic inheritance of learned memories. Independent child state does not make the transfer biological. | **CONTRACT**; [inheritance evaluation](evaluation.md) is needed before fitness claims. |
| <a id="be-17"></a>BE-17 — [Rare newborn mutation](mutation.md) | **INDIRECT**, [P08](biological-references.md#p08) demonstrates mutations accumulating during mammalian lives. | **STYLIZED**: rare Gaussian neural-weight perturbation is not DNA mutation; birth-only implementation omits somatic mutation. It does not change the whole species. | **CONTRACT; UNISOLATED** for adaptation; source is a limitation/counterexample, not validation of birth-only mutation. |
| <a id="be-18"></a>BE-18 — [Lineage and self-sufficient offspring champions](strong-lineage.md) | **ENGINEERING** selection/curation objective. | **STYLIZED**: generation, food/kills and productive descendants are designer-defined rank proofs, not measured inclusive fitness. Species/sex winner archives and episode chaining are experimental machinery. | **MIXED** [selection decisions](biological-feature-decisions.md); high rank is not out-of-world generalization. |

## Vision, memory and scent

| ID / mechanism and implementation guide | Biological basis | Approximation and limits | WTF evidence |
| --- | --- | --- | --- |
| <a id="be-19"></a>BE-19 — [Heading, field of view and occlusion](observations.md) | **EMPIRICAL**, [P09](biological-references.md#p09): starlings use visual regions differently for predators and conspecifics. | **STYLIZED; TAXON-DEPENDENT**: hard heading cones, wall LOS, flat acuity and fresh 150°/210° role defaults do not reproduce bird retinas or establish universal prey/predator vision. | **MIXED** [visual-field decision](biological-feature-decisions.md#needs-evidence-not-yet-a-removal-verdict); no established kill advantage for wider field. |
| <a id="be-20"></a>BE-20 — [Top-k targets, fuzzy categories and V7/V8 vectors](observations.md) | **ENGINEERING** sensory compression; P09 provides only a broad selective-attention analogy. | **ENCODING**: exact relative positions, soft near/far values, configured species roles and nearest-k slots are not experimentally measured neural codes or cognitive limits. | **CONTRACT; UNISOLATED** for each encoding's ecological benefit. |
| <a id="be-21"></a>BE-21 — [Visual movement history and last-seen confidence](tracking.md) | **EMPIRICAL**, [P10](biological-references.md#p10): dragonfly interception is consistent with predictive internal models. | **ENCODING; TAXON-DEPENDENT**: k-step buffers, summary bearings and linear confidence fading are not that animal's measured memory algorithm. Hidden future movement is not revealed. | **CONTRACT; UNISOLATED** for hunting/mating benefit. |
| <a id="be-22"></a>BE-22 — [Following ground scent trails](tracking.md) | **EMPIRICAL**, [P11](biological-references.md#p11): rats actively follow odor trails. | **STYLIZED; TAXON-DEPENDENT**: automatically sensed local trail patches omit sniffing actions, airflow, diffusion, chemical transport and substrate dependence. | **CONTRACT; UNISOLATED** for the chosen radius/lifetime. |
| <a id="be-23"></a>BE-23 — [Anonymous blended or species/sex scent fields](tracking.md) | **EMPIRICAL** for chemical sex/individual information in mice, [P12](biological-references.md#p12); **INDIRECT** for WTF mixtures. | **ENCODING; TAXON-DEPENDENT**: blending, anonymous identity removal, four-value bearing/strength/freshness and legacy channels are choices. Darcin shows that real scent can retain individual information; universal indistinguishability is not supported. | **CONTRACT; UNISOLATED** for blending versus separated cues. |
| <a id="be-24"></a>BE-24 — [Night-dependent sensing](day-night.md) | **EMPIRICAL**, [P13](biological-references.md#p13): hawkmoths retain color discrimination in dim light. | **STYLIZED; TAXON-DEPENDENT**: light-based radius modifiers do not model adaptation or spectral acuity; night need not make every species equally blind. Top-k is a separate setting. | **CONTRACT; UNISOLATED** for modifier calibration. |

## Habitat, terrain and daily cycles

| ID / mechanism and implementation guide | Biological basis | Approximation and limits | WTF evidence |
| --- | --- | --- | --- |
| <a id="be-25"></a>BE-25 — [Uphill effort and terrain costs](physics.md) | **EMPIRICAL** in humans, [P14](biological-references.md#p14); **INDIRECT** for other species. | **STYLIZED; TAXON-DEPENDENT**: a grid elevation charge and reward penalty omit gait, speed and downhill biomechanics; no universal slope multiplier is established. | **CONTRACT**; [calibration](calibration.md) records simulation recommendations. |
| <a id="be-26"></a>BE-26 — [Swim action, currents and crossing](physics.md) | **ENGINEERING** for this action/energy/health gate; water advection is a physical analogy, not a biological citation. | **STYLIZED; TAXON-DEPENDENT**: discrete entry, drift, health eligibility and costs are not hydrodynamics or a measured swimming-capacity model. | **CONTRACT; UNISOLATED** for crossing realism. |
| <a id="be-27"></a>BE-27 — [Aquatic stranding and poor land vision](food-web.md) | **INDIRECT**; [P15](biological-references.md#p15) demonstrates terrestrial plasticity in an amphibious fish and limits generalization. | **STYLIZED; TAXON-DEPENDENT**: severe dry-ground damage, short land-target sight and stranded radius/top-k limits have no direct empirical fit here. Not all aquatic animals have the same terrestrial tolerance or visual optics. | **CONTRACT; UNISOLATED** for these exact damage/visibility rules. |
| <a id="be-28"></a>BE-28 — [Flying movement and energy](food-web.md) | **EMPIRICAL**, [P16](biological-references.md#p16): wind-tunnel budgerigar flight has substantial metabolic demand. | **STYLIZED; TAXON-DEPENDENT**: uniform extra movement cost, river immunity and shared-grid attack reach omit altitude, landing and flight mechanics. The paper does not show all flight costs more than walking per distance. | **CONTRACT; UNISOLATED** for the flight multiplier. |
| <a id="be-29"></a>BE-29 — [Sunlight cycle and species modifiers](day-night.md) | **INDIRECT**, P13 supports light-sensitive sensory differences; no direct fit for this activity/metabolism schedule. | **STYLIZED**: deterministic dawn/noon/dusk brightness is not an endogenous circadian clock, seasonal photoperiod, sleep or temperature model. Visual UI brightness is not independent evidence. | **CONTRACT; UNISOLATED** for ecological benefit. |
| <a id="be-30"></a>BE-30 — [Maps, obstacles, enclosures and resource placement](geography.md) | **ENGINEERING** controlled geography. | **STYLIZED**: impassable cells, land bridges, banks, hilltops and guarded valleys are synthetic habitat geometry; openness-based extra sight is not optical simulation. | **CONTRACT**; map-specific outcomes do not validate real landscapes. |

## Association, competition and shared learning

| ID / mechanism and implementation guide | Biological basis | Approximation and limits | WTF evidence |
| --- | --- | --- | --- |
| <a id="be-31"></a>BE-31 — [Local groups and same-species following](social-learning.md#optional-local-groups-and-learned-following) | **EMPIRICAL**, [P17](biological-references.md#p17): mosquitofish trajectories support inferred local attraction/repulsion and nearest-neighbor responses. | **ENCODING; TAXON-DEPENDENT**: peer counts, center and headings are provided cues, not compulsory movement. The study did not find explicit neighbor-heading alignment, so it cannot validate that cue as a universal rule. | **MIXED** [group/transfer decisions](biological-feature-decisions.md#local-group-observations-and-learned-following); proximity alone is not learned cooperation. |
| <a id="be-32"></a>BE-32 — [Same-species challenges and limited conflict](competition.md) | **THEORY**, [P18](biological-references.md#p18): game-theoretic conflict can favor restrained strategies. | **STYLIZED**: learned challenge, health/energy winner score and damage are not a fitted contest-assessment mechanism; theory does not prove these fights are biologically calibrated. | **CONTRACT**; competition can harm breeding survival; [calibration](calibration.md). |
| <a id="be-33"></a>BE-33 — [Preference-threshold fights, priority and safe yielding](competition.md) | **ENGINEERING** action-resolution protocol. | **STYLIZED**: both scores above a threshold, probability/softmax conversion, priority and forced safe yielding are not observed measures of biological need or motivation. | **CONTRACT; UNISOLATED** for general survival/association benefit. |
| <a id="be-34"></a>BE-34 — [Witnessed feeding and danger](social-learning.md#biological-motivation-and-limits) | **EMPIRICAL**, [P19](biological-references.md#p19), [P20](biological-references.md#p20): local foraging learning in guppies and observed fear conditioning in rhesus monkeys. | **ENCODING; TAXON-DEPENDENT**: visible outcome summaries are a social-learning analogy, not direct access to another brain's numerical reward. | **CONTRACT; UNISOLATED** for the exact witness categories/window. |
| <a id="be-35"></a>BE-35 — [Persistent collective species/action knowledge](social-learning.md) | **INDIRECT**, [P21](biological-references.md#p21): socially transmitted techniques persist in wild great tits. | **STYLIZED**: globally pooled species statistics bypass local encounter networks, communication costs and diffusion delay. Across-episode tables are experimenter memory, not literal animal-to-animal telepathy or genetic memory. | **CONTRACT; UNISOLATED** for each pooling schedule; persistence of data is not proof brains use it. |
| <a id="be-36"></a>BE-36 — [General and context consequences, averaging and episode publication](learning/consequence-pipeline.md) | **ENGINEERING** statistical estimators and update schedules. | **ENCODING**: action-conditioned summaries available despite current masks, confidence/prior baselines, cumulative viewer averages and boundary publication are not measured cognition. Viewer averages do not replace training inputs. | **CONTRACT; UNISOLATED** for the selected schedule/combination. |
| <a id="be-37"></a>BE-37 — [Auxiliary prediction and late consequence adjustment](learning/consequence-pipeline.md) | **ENGINEERING** machine-learning architecture. | **ENCODING**: auxiliary objectives and pre-prediction logit/value adjustments are not evidence that animals consciously plan first and consider consequences last. Eligibility masks remain physical constraints. | **CONTRACT; UNISOLATED** for causal learning improvement. |
| <a id="be-38"></a>BE-38 — [GEP matching and selective forgetting](gep.md) | **ENGINEERING** non-neural RL/case matching; P19/P21 provide only broad learning analogies. | **ENCODING**: cosine/distance matching, significance retention and private plus species case estimates are not a tested animal memory mechanism; GEP food/reward cases differ from visible-only witness outcomes. | **SCOPED** [mixed-policy calibration](calibration.md#seaside-ppo-preygep-predator-survival-profile); no isolated evidence for biological memory realism. |
| <a id="be-39"></a>BE-39 — [RL feedback, masks and independent brains](feedback-review.md) | **ENGINEERING** training machinery. | **STYLIZED**: PPO/DQN/other learners, scalar rewards, action masks, private optimizers, network depth and random seeds do not implement a biological nervous system or establish instinct. | **CONTRACT**; [evaluation](evaluation.md) must separate learned policy changes from physical calibration and curation. |
| <a id="be-40"></a>BE-40 — [Removed pursuit/cycle reward controls](biological-feature-decisions.md#completed-removals) | **ENGINEERING** rejected shaping controls. | **RETIRED** runtime controls; retained historical explanation is not a recommended option. Their failure in a scoped comparison says nothing universal about biological pursuit or reproductive cycles. | **RETIRED; MIXED** existing comparisons; do not reintroduce from documentation examples. |

## What remains unsupported or outside scope

No inspected paper supplies this project's exact health/energy units, reproduction
radii, mutual visual/intent rule, top-k limits, age curves, combat floors, scent
lifetimes, four-value mixture encoding, reward weights or probability contest
thresholds. These remain configurable modeling choices. A named species in a JSON
file is not automatically a physiological model of its real-world namesake.

Important omissions include gestation/incubation, dependent offspring and parental
care, body-size development, injury repair, disease, genetics, olfactory chemistry,
sleep and seasonal ecology. They are omissions, not proposed changes or claims
that existing abstractions should be removed. Support from one taxon must not be
transferred to another without justification. In particular, broad “predators
learn faster,” “all fish cannot see land,” “all animals senesce identically,” and
“birth-only mutation mirrors biology” claims are not established here.

## Audit trail and maintenance

The contract inventory cross-checks `environment.schema.json`, species/config
normalization, Python simulation modules (`world`, `aging`, `reproductive_drive`,
`mate_seeking`, `feeding`, `habitats`, `vision`, `perception`, `tracking`,
`association`, `competition`, `preference_contests`, `social`, `day_night`), the
corresponding native core, learning/consequence/mutation/GEP interfaces, and the
linked canonical guides. **CONTRACT does not mean every branch has been newly
retested by this literature audit.** Existing regression/parity checks concern
implementation; their role is described in [development](development.md).

Simulation assessments above summarize existing maintained decisions, not new
experiments. See [feature decisions](biological-feature-decisions.md),
[calibration](calibration.md), [experiment decisions](experimentation.md) and
[evaluation requirements](evaluation.md). Unavailable historical raw artifacts and
co-evolving single-chain limitations remain as documented there. Do not upgrade
SCOPED to general efficacy, or UNISOLATED to failure, without suitable evidence.

When adding/changing a biological rule:

1. Add or update its BE row and link the canonical implementation guide.
2. Verify the original paper's identity and relevant claim, recording taxon,
   study type and access limits in the paper ledger. Do not cite a review as a
   substitute for an uninspected primary result.
3. State exactly what is simplified, unsupported, omitted or taxon-dependent;
   distinguish a default chosen for gameplay from an empirically fitted value.
4. Update simulation evidence only from the appropriate controlled comparison;
   retain negative/mixed findings and provenance in the decision/calibration
   system rather than copying run histories into guides.
5. Check navigation, anchors and source-to-doc consistency. A documentation audit
   must not silently alter the simulation to agree with a cited paper.
