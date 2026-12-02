# Tutorial 7: Configure a selective food web across habitats

[Tutorial hub](../tutorial.md) · [Food-web definitions](../food-web.md) · [Map and species overview](../geography.md#coastal-watershed-with-four-species)

Use the current source checkout and Python 3.12+. This tutorial starts with a
complete preset; no notebook, hand-built controller or saved weights are needed.
Its four A2C species keep private brains. It is a workflow example, not a
calibration result or a promise of stable populations.

## Run the provided setup

```sh
.venv/bin/python -m work.build_native_engine
.venv/bin/python -m wtf run coastal_watershed \
  --engine cpp --runs 1 --seed 100 --progress
.venv/bin/python -m wtf view --results results
```

Use `--engine python` instead if you want the reference implementation; it does
not need a native build. For a quick smoke run, append `--steps 100`. Native
capability 13 is required; a stale extension should be rebuilt rather than used
with incomplete habitat rules.

Load the recording in the local viewer and select an animal. Fish should begin
in water; flying animals can begin on either surface. The top pane includes an
omnivore total, and per-species populations and activity remain separate in the
metrics dashboard. Inspect V8 edible/threat inputs and the habitat cues in the
agent inspector or open the separate saved-brain input playground.

## Make a local variant

The following complete script copies the maintained definition, changes one
food preference and threat list, validates it, and writes an ignored local JSON.
All required species, brain, map, capture and lifecycle fields come from the
starting preset.

```python
import json
from pathlib import Path

from wtf import load_config
from wtf.config import validate
from wtf.learning.brain import observation_inputs
from wtf.simulation.compact_observations import compact_layout

config = load_config("coastal_watershed")
config["name"] = "my_coastal_food_web"
forager = config["species"]["forager"]
forager["feeding"]["prey"]["fish"]["energy_per_kill"] = 40
forager["feeding"]["prey"]["fish"]["reward_multiplier"] = 1.1
config["species"]["bird"]["feeding"]["threats"] = ["forager"]

# Deliberately change the preset's water quota for this custom example.
# This is a subset of patch_count, not an additional number of patches.
config["resources"]["aquatic_patch_count"] = 44
# Water supply is independent of land supply. These are example values,
# not an adopted survival calibration.
config["aquatic_resources"] = {
    "capacity_per_patch": 20,
    "initial_quantity_per_patch": 12,
    "growth_per_step": 0.1,
    "appearance": "algae",
}
validate(config)

for name, spec in config["species"].items():
    template = config["brains"][spec["brain"]]
    print(name, spec["habitat"]["mode"], observation_inputs(template))
    print(list(enumerate(compact_layout(template).names)))

output = Path("environments/local/my_coastal_food_web.json")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(config, indent=2) + "\n")
print(output)
```

Run from the checkout root, then:

```sh
.venv/bin/python -m wtf run environments/local/my_coastal_food_web.json \
  --engine cpp --runs 3 --steps 1000 --seed 100 --progress
```

This starts a new experiment. Matching species/sex champion chaining can occur
between its episodes under the configured selection policy. Add
`--no-chain-brains` if those episodes should start independently. A champion
warm start and an exact checkpoint resume are different operations.

## Extend or change the community

- Copy a complete species and its brain template to add another identity.
  Update every feeding/threat reference that should point to it; unknown names
  are rejected. Mating and champions remain exact-species/sex specific.
- Use `diet: "omnivore"`, explicit `feeding`, and both body feeding field sets
  when resources and animals are edible. Include `eat` and `attack` in the
  ordered action contract. Use `challenge` for same-species aggression.
- Choose `habitat.mode` independently of diet. An aquatic hunter or flying
  resource eater is configured using the same mechanisms; this preset simply
  starts with four roles.
- Keep enough connected suitable habitat and food for the selected populations.
  Mixed habitats require explicit obstacles and cannot use enclosure `placement`.
- Changing the learner uses the [policy configuration checklist](../extending-policies.md).
  Keep the complete learner-specific fields; replacing only `type` is insufficient.

Food values change energy and individual feedback; they do not tell the brain
to attack. Threat lists supply information; they do not force escape. Inspect
actual choices and outcomes before claiming that a preference or danger response
was learned. Larger experiments should use [controlled evaluation](../evaluation.md)
and an explicit [recording/retention policy](../artifact-retention.md).

## Preserve saved artifacts

V8 requires fresh or matching observation signatures; V7 archives cannot be
silently padded or relabeled. An exact restore retains captured feeding/habitat
rules and the private consecutive-stranding state. Existing V1–V7 replays remain
readable. See [the compatibility policy](../compatibility.md) before transferring
brains or shared consequence knowledge between different food webs.
