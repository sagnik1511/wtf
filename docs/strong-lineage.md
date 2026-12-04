# Self-sufficient lineage selection

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Champions and inheritance](brain-library.md) · [Life cycle](lifecycle.md) · [Configuration fields](configuration-reference.md)

Fresh species of both diets use `lineage` with `lineage_qualification: "self_sufficient"`.
Each species still owns independent female/male champion pools and each animal
keeps its private learner. This is a curation rule, not an observation, reward,
automatic mating decision or shared neural network. Predator radius 3 and mutual
consent are unchanged in maintained presets.

![Feeding evidence, productive offspring and champion storage](assets/structures/self-sufficient-lineage.svg)

## Evidence required

A personal proof requires all of the following at an observed step:

- An evidence window at least `lineage_min_age_steps` long. Its default is the
  species' central reproduction maturity age, at least one step.
- Actual food/prey energy gained at least `min_energy_gained`, defaulting to
  species initial energy. Opening energy and newborn energy are not food gains.
- Earned food energy covering realized energy debits at the configured coverage
  threshold (default 1.0). Movement, terrain, living and parent birth costs enter
  through the observed energy balance.
- At least two personal kills for hunters; resource eaters need no kills.
- Positive remaining energy and health strictly above the mating-health threshold.

The compact ledger accumulates:

```text
realized debit += max(0, previous energy + new realized food gain − current energy)
```

It uses existing post-step body counters, with no extra world event stream or
replay fields. Realized debits exclude demand that could not be paid while an
animal was starving; this is not the analyzer's nominal energy-demand coverage.
The food minimum, kill minimum and health/energy gates make the evidence stronger
than surviving on initial reserves. Proof is historical and latched once earned;
it does not claim permanent self-sufficiency or guarantee later survival.

A child must earn its **own** proof before either known parent gets one productive
child credit. Both parents receive one credit; repeated observations and repeated
ancestry cannot credit that child twice to the same parent. There is no credit
merely for birth, maturity or belonging to a large founder family.

## Ranking and fallback

The rank compares left to right:

1. Qualification tier: **1** for a personally proven parent with enough productive
   children; **0** for personal proof alone; **−1** without personal proof.
2. Number of direct self-sufficient children, for fully qualified parents.
3. Biological generation capped at `generation_cap`, for fully qualified parents.
4. Proven descendants in the strongest founder family, for personally proven animals.
5. That family's kills per animal-step for hunters, or food energy per animal-step
   for resource eaters, for personally proven animals.
6. Existing personal kills/age for hunters or age/food for resource eaters, then health.

Thus a childless high-generation animal cannot displace a proven parent solely
because of ancestry. Provisional champions remain available when no animal meets
all gates. `lineage.qualified` means tier 1; promotion guards continue to retain
qualified incumbents over unqualified candidates. Strict best-so-far retention
still compares the complete rank, independently for each species and sex.

Families retain compact counters for deceased members. A living parent's rank
can improve when a child proves itself. The system does not retain or reconstruct
a deceased parent's controller to retroactively rescore it after later child success.

## Configure another policy

All existing selection criteria remain supported. Set the species configuration
explicitly to choose an alternative:

```json
"champion_selection": {"criterion": "lifespan"}
```

Original generation-first lineage is available as:

```json
"champion_selection": {
  "criterion": "lineage",
  "lineage_qualification": "legacy"
}
```

Strong lineage supports per-species tuning:

```json
"champion_selection": {
  "criterion": "lineage",
  "lineage_qualification": "self_sufficient",
  "lineage_min_age_steps": 100,
  "lineage_self_sufficiency": {
    "min_energy_gained": 80,
    "min_kills": 2,
    "min_energy_coverage": 1.0,
    "min_offspring": 1,
    "generation_cap": 3
  }
}
```

The example uses the standard hunter energy/maturity values; adjust each species
separately. These values affect champion qualification, not physical reproduction
age, radius or consent. Resource-eater species can opt into the same policy;
their default kill minimum is zero and food minimum follows their own initial energy.
Explicitly selecting a non-lineage criterion preserves that criterion. Fresh
hunter configurations selecting lineage without a qualification choose the new
standard; use `legacy` explicitly for comparisons with the original rule.

## Checkpoints, brains and playback

Strong policy metadata is version 2; original lineage remains version 1.
Shared-library selection and incumbent rank seeding require matching policies,
including the derived health threshold. Existing compatible weights remain usable, but ranks from
unlike policies are not comparable. Explicit-path warm starts preserve an unlike
policy’s original rank as `source_rank`; neither that rank nor its qualification
flag seeds current-policy retention. Exact checkpoint restore/import keeps its
captured rules; omitted qualification in a historical checkpoint remains legacy.

Checkpoint ledgers keep previous energy, evidence-window baselines, realized
cost, proof flags, known parent IDs and productive-child counters. They never
store dead controllers or expand brain signatures. If a partial imported ledger
lacks feeding history, observation starts a new evidence window and marks history
partial; past feeding and successful children are not invented.

Replay and agent-inspector behavior are unchanged. Champion metadata records
personal proof, productive offspring, qualification and the exact rank. A native
binary predating this policy must be rebuilt; stale binaries are rejected rather
than silently applying the older rule.
