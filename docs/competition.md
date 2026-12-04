# Same-species competition

[Biological support and modeling limits](biological-evidence.md) · [Primary-paper ledger](biological-references.md)

[Worlds and species](worlds/index.md) · [Physics](physics.md) · [Rewards](rewards.md) · [Configuration](configuration.md)

The default **challenge** mode lets an animal choose `challenge` against a
nearby same-species animal, including aggression without a shared objective.
The current checkout also offers opt-in **preference** mode: same-species claims
on a cell or scarce resource food are resolved from each animal's selected-action
preference, with fighting only when both preferences exceed a threshold.
Preference mode has no aggression-only targets and no `challenge` output.

These are alternative per-species mechanisms, not shared brains. Fresh runs and
maintained presets retain challenge mode; set `competition.enabled: false` to
disable competition. Exact checkpoints retain their captured rules. The new
preference mode is source-only after published package 0.1.0.16; no defaults or
calibration are promoted by adding it.

The following figure describes **challenge mode**; the preference decision flow
appears in the next section.

![Challenge contexts, resolution and playback markers](assets/diagrams/competition.svg)

## Optional preference-based contests

![Selected-action scores resolve shared cells or scarce food, with conditional fighting and safe yielding](assets/diagrams/preference-competition.svg)

Set these fields inside a species' `competition` object:

```json
"competition": {
  "enabled": true,
  "mode": "preference",
  "preference_threshold": 0.5,
  "score_temperature": 1.0,
  "food": true,
  "blocked_path": true,
  "aggression": false,
  "damage": 5.0,
  "energy_cost": 1.0
}
```

Threshold is in `[0,1]`; temperature is in `[0.000001,1000]`. Omitted values in
this mode are 0.5 and 1.0. Both `food` and `blocked_path` can be controlled
independently. Aggression must be false; fresh preference configurations fill
that omission as false. **Remove `challenge` from the species' ordered
`allowed_actions` and the matching brain `observation_actions`.** Selecting this
mode never silently removes outputs or converts saved weights. If another
species shares a template but needs a different ordered menu, give it a separate
template. Use fresh matching brains when the menu changes.

For example, create an ignored local configuration from the maintained PPO
preset, then validate it before running:

```python
import json
from pathlib import Path
from wtf import load_config
from wtf.config import validate

config = load_config("ppo")
for species in config["species"].values():
    species["competition"].update(
        enabled=True,
        mode="preference",
        preference_threshold=0.5,
        score_temperature=1.0,
        aggression=False,
    )
    species["allowed_actions"] = [
        action for action in species["allowed_actions"] if action != "challenge"
    ]
    config["brains"][species["brain"]]["observation_actions"] = list(
        species["allowed_actions"]
    )
validate(config)
path = Path("environments/local/ppo_preference.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(config, indent=2) + "\n")
```

```sh
.venv/bin/python -m work.build_native_engine
.venv/bin/python -m wtf validate environments/local/ppo_preference.json
.venv/bin/python -m wtf run environments/local/ppo_preference.json \
  --engine cpp --runs 3 --steps 1500 --seed 100 --progress
```

This is a mechanics example, not evidence that the settings improve survival.
The existing `competition` preset continues to demonstrate challenge mode.

### Which preferences are compared?

For every enabled animal, the experiment reads the current policy distribution
or action-value scores **before choosing**, using the same current observation,
late consequence adjustment, applicable action mask and recurrent decision state.
After the animal selects an action, only that action's normalized score is used
for contention. A resident's score can therefore describe its chosen `rest`,
turn or other action; it is not a separately predicted desire to hold its cell.

| Controller output | Contest score at temperature T |
| --- | --- |
| Probability policies, including ordinary/masked PPO, A2C and recurrent variants | Final action probabilities at T=1; otherwise normalize `p(action)^(1/T)` across the action menu |
| Q-network, DQN, DDQN, QR-DQN and GEP action values | Numerically stable `softmax(action_values / T)`, excluding masked actions where supplied |
| Random baseline | Uniform score over the configured action menu |

All fourteen neural algorithms plus non-neural GEP support this mode. Parameters,
optimizers, random streams, personal memories and trial rollouts remain private.
The comparison does not pool rewards or weights. GRPO trials use scores from
their actual trial memory/state rather than reusing the real-world decision.

**These scores are relative action preferences, not calibrated biological need
or comparable hunger units.** Different brains can have different confidence and
value scales. A low-temperature setting sharpens scores and can make threshold
crossings more frequent; high temperature flattens them. It changes contest
scoring only, not policy sampling, exploration or the action probabilities used
by the learner's objective. DQN exploration may choose an action with a low
softmax preference. A near-uniform policy may produce no fights at threshold
0.5; proximity or hunger alone does not override that threshold.

### Movement masks admit a contest attempt

For masked PPO and GEP in preference mode with `blocked_path: true`, a movement
into a living same-species resident's cell can remain selectable when it would
be physically legal with that resident absent. Only destination occupancy is
ignored for this check: terrain, swim-entry, health and energy requirements still
apply. Other-species occupants and physically illegal destinations remain masked.
This allows the brain to request a contested move; it does not predict the rival's
score, a fight winner or an available safe retreat. A selected attempt can still
stay blocked during resolution. Mating masks, mating radii and mutual
visibility/consent are unchanged.

### Shared objectives, priority and fighting

- **Shared free cell:** animals choosing movement/swimming can claim the same
  legal destination. When `blocked_path` is enabled, each same-species group
  selects one representative through preference resolution. Different species
  never fight each other through this mechanism; representatives still enter the
  existing cross-species destination lottery.
- **Occupied cell:** a selected movement can be blocked by a living member of
  the same species. After normal movement and river drift, resolve that mover's
  selected-action score against the resident's selected-action score if the
  original intended destination is still relevant. The destination must be legal
  when excluding the resident; walls, swim-entry or other physical failures do
  not become a contested path.
- **Scarce resource food:** at least two same-species animals must both choose
  `eat` and reach the same first available patch. A contest is considered only
  when patch quantity is **strictly less** than their summed attainable bites,
  limited by bite size and remaining energy capacity. Hunting the same animal
  does not create a food-patch contest.

Rank claimants by selected score, breaking ordering ties by identity. With more
than two claimants, only the two highest-scoring candidates can fight; lower
claimants yield priority. Fighting requires **both scores strictly greater than**
`preference_threshold`, positive health, energy greater than contest effort and
current habitat suitability. Each participant can fight at most once that step.
Equality to the threshold does not qualify. When the fight gate fails, the highest
preference receives priority, with exact top-score ties using the seeded world
RNG. There are no aggression-only fights when animals simply stand nearby.

When a fight qualifies, both participants pay `energy_cost`. The winner is still
chosen by current `health/max_health + energy/max_energy` **after that effort**;
exact strength ties use seeded RNG. It need not be the higher-preference animal.
The winner deals the configured bounded damage, which can be lethal. Existing
harm/energy feedback applies; no new win reward, predation-kill credit or kill
energy is introduced. Preference ranking itself costs no contest effort and
causes no combat damage.

### Safe yielding and movement costs

A mover receiving priority over an occupied cell can advance only if its normal
movement rules allow entry and the living resident can retreat. A lower-priority
resident tries a cardinally adjacent free cell, preferring greater distance from
the mover and then coordinate order. The exit must obey walls, occupancy,
movement/climb rules and the resident's habitat suitability, and the resident
must have **more energy than** the extra retreat charge. Thus land animals are
not pushed into water, aquatic animals are not pushed onto unsuitable ground,
and flight retains its own configured habitat/movement rules.

If no safe affordable exit exists, the path stays blocked. No swap into the
mover's occupied origin or free teleport occurs. A dead loser needs no retreat,
but normal movement eligibility still applies. Winning a fight does not guarantee
movement, and a winning resident keeps its cell. Passive yielding without a fight
uses the same legal exit checks.

The yielding resident pays its extra ordinary movement cost, including habitat
movement multiplier, plus terrain/uphill effort. The mover pays ordinary selected
movement demand once and its normal successful terrain/swim effort. A resident
that selected a movement still pays that action's ordinary demand separately;
forced yielding does not replace its selected action. Living demand, water
maintenance, stranding, aging and other normal feedback remain in force.

### Optional age-scaled contest damage

When a species explicitly configures [`aging.combat`](lifecycle.md#optional-age-scaled-hunting-and-contest-damage),
both competition modes scale damage by the winner's action-start age, explicit
combat maturity and private senescence onset. This affects actual damage only:
preference gates, contest effort and health-plus-energy winner strength remain
unchanged. The same factor scales hunting attacks. No combat configuration means
the existing base damage is retained; no new score or age field is recorded.

### APIs, playback and runtime boundaries

`Experiment` and the C++ session supply these scores automatically. For direct
world control, `World.step(actions, preferences={animal_id: selected_score, ...})`
requires exactly one finite score in `[0,1]` for every enabled preference-mode
animal, with no extra identities. Missing/invalid scores reject before the step
changes state. The internal C++ `World::advance` counterpart accepts the
corresponding map. External callers are responsible for providing scores from their selected
actions; these low-level APIs do not own brains.

Scores are ephemeral: there is no new observation block, checkpoint score cache
or replay stream. Actual fights reuse existing `contest_won`/`contest_lost`
animations, damage, context banners and competition counters. Passive retreat
records `displaced` with cause `yield`; it is not a fight and does not increment
COMPETITION. Food priority grants one ordinary bite, not a duplicate turn; other
eaters may consume what remains. Saved replay readers need no new codec. Exact
decision scores are not persisted: a sampled post-step prediction describes that
then-current next-decision state, not necessarily the score that resolved the
preceding contest. Do not reconstruct or invent threshold explanations from it.

The new mode needs native capability **20**; rebuild the optional engine and
restart existing processes. Existing absent-mode captures keep challenge semantics;
resume uses captured rules, not a newly edited preset. Source support does not
mean the published 0.1.0.16 package contains this mode. Current scoring adds a
read-only forward/diagnostic pass for enabled animals. The C++ path keeps it on
native CPU with no Python callback per step. No speedup, memory saving, GPU
validation or ecological benefit is claimed from this implementation.

<a id="try-the-preset"></a>

## Challenge-mode example and defaults

The sections below describe the existing default challenge mode. They are not
the preference-mode score/threshold rules above.

[`competition.json`](../environments/competition.json) copies the maintained
masked-PPO setup and enables challenges for both species. It is a mechanics
example, not a calibrated improvement in population stability.

```sh
.venv/bin/python -m wtf.cli environments/competition.json --runs 1 --seed 100 --progress
```

In challenge mode, fresh loaders add `challenge` to enabled species and align matching V7 action
metadata. The resolved per-species defaults are:

```json
"competition": {
  "enabled": true,
  "damage": 5.0,
  "energy_cost": 1.0,
  "food": true,
  "blocked_path": true,
  "aggression": true
}
```

Omitting the object, or omitting `enabled` in a fresh configuration, enables
contests. Set the following per species to disable physical competition:

```json
"competition": {"enabled": false}
```

An explicitly listed `challenge` remains in the action menu when disabled, keeping
that model's signature intact; it has no valid contest opportunities. Remove it
from `allowed_actions` and matching V7 `observation_actions` if you also want a
smaller policy menu. V7 templates shared by species must keep identical ordered
menus; use separate templates when opting out changes one species' action list.

Adding this output changes brain signatures (and optional action-indexed input
blocks). To start from old weights, disable competition and use the old ordered
action/observation menu. Exact restores and native imports bypass fresh defaults;
captured legacy absence remains disabled. The low-level `World` and `validate`
execute/check captured contracts verbatim. Explicit `enabled: true` still requires
the action in those low-level contracts; fresh constructors add it automatically. The switches for food,
blocked paths and aggression can be enabled independently. All three default to
true within enabled competition. For aggression alone, set `food: false` and
`blocked_path: false`, leaving `aggression: true`. Full field constraints are in
[the schema reference](configuration-reference.md).

## What is contested

| Situation | Eligibility | Winner's priority |
| --- | --- | --- |
| Shared resource food | Both animals can reach the same first available patch; the neighbour chooses `eat` or `challenge` | One normal bite before ordinary eaters; capacity, bite size, conversion and patch quantity still apply |
| Aggression | Any cardinally adjacent living same-species animal; no food or movement objective required | Configured damage only; no automatic feeding or displacement |
| Blocked path | A living same-species animal occupies the cell directly ahead | A winning challenger can advance after the blocker retreats into a legal free neighbouring cell; a winning defender stays in place |

Food contests apply to resource-eating species. Predators can challenge their
own species over blocked space or through aggression; hunting the same prey does not create a shared
resource-patch contest or an automatic fight. Different named species never
qualify as same-species opponents, even when they have the same diet.

Both participants must currently occupy habitat-suitable cells. Land, aquatic
and flying species retain their configured habitat rules. Food/path contests target the cell
directly ahead. Aggression can also target side or rear neighbours: prefer an
eligible front neighbour, otherwise the adjacent animal with the smallest ID.
Targets are physical neighbours, not a species-wide effect. Food takes precedence when both food
intent and path blocking apply. If a food-only challenger's opponent rests,
turns or does something else, the food contest falls back to a path contest if enabled, then aggression if
enabled; otherwise it fails. Food and path objectives take precedence over
aggression for an eligible front neighbour.

## Resolution and costs

In challenge mode, normal movement and river drift happen first, then challenges resolve, followed
by feeding, predation, metabolism, deaths and reproduction. A potential target
can move away before the contest phase. Each animal participates in at most
one contest per step; reciprocal challenges produce one contest, not two hits.
When several animals challenge the same neighbour, existing animal iteration
order determines the first eligible pairing.

Contest strength is **current health / maximum health + current energy /
maximum energy**, after explicit challenge effort is charged. Higher strength
wins; exact ties use the world's seeded RNG. Each explicit challenge attempt
pays `energy_cost`, including failures and losses, in addition to ordinary
living demand. A defender does not pay challenge effort unless it also chose
`challenge`. Both parents' consent rules remain separate; choosing a challenge
cancels pending mating intent.

The winner deals up to configured base `damage` actual health damage to the loser,
optionally scaled by its [age-combat factor](lifecycle.md#optional-age-scaled-hunting-and-contest-damage). A contest
can be lethal, but produces neither predation kill credit nor kill-energy
rewards. An animal killed in this phase cannot feed or attack afterward.

A food winner receives the first normal bite as part of resolving the contest;
it does not also get a second feeding turn. Other eaters may consume what is
left. A defending animal can win food priority without having chosen a challenge.

For a winning challenger to advance, the loser must retreat to an empty legally reachable
adjacent cell, or have died in the contest. Retreat prefers the legal cell
furthest from the challenger, with coordinate ordering for ties. Obstacles,
occupancy and climb limits still apply; no swap into the challenger's old cell
is permitted. If no legal retreat exists, neither body moves, although the
contest damage still applies. Successful retreat and advance each charge their
own ordinary movement and uphill costs before metabolism. A defender that wins
keeps its cell; it does not automatically push its challenger.

## Learning, inspection and artifacts

All fourteen neural controllers support the challenge action. The optional
preference mode above instead uses existing selected-action scores and no challenge output. Maskable PPO exposes it only when the
current physical opportunity exists; the mask does not read a neighbour's
forthcoming action or predict later movement. Other controllers can try an
unavailable challenge and receive ordinary failed-action feedback.

Existing reward coefficients apply: actual harm uses damage feedback, challenge
and displacement demand uses `per_energy_cost`, and an unsuccessful explicit
choice uses `failed_action`. A resolved losing challenge is a contest outcome,
not an additional failed-action penalty. No separate win bonus is added.
Positive damage rewards can encourage fighting, so review their balance with
energy demand and harm rather than assuming cooperation will emerge.

Replay events preserve attempts, resolved choices, winners/losers, damage,
food intake and explicit displacement positions. The viewer shows expanding
solid gold winner halos and a contracting dashed red loser ring connected at
recorded fight locations. Bodies are not moved by the drawing. Reduced motion
keeps distinct static rings. The **COMPETITION** banner reports context and step;
exact won/lost, opponent and damage details stay in the selected inspector,
without requiring brain diagnostics. There is no board winner label.

Highlights last 12 recorded frames without pausing playback. They carry across
sequential chunks and retain at most 32 contests, adding no replay storage.
Competition deaths have separate amber **COMPETITION** death badges for either
diet. Banners overlay the board, leaving its size unchanged. Colors follow the
interface theme. Restart the playback server and refresh after updating readers
and JavaScript.

The top **COMPETITION** counter counts resolved contests cumulatively through
the current recorded frame, not attempted challenges or competition deaths.
Backward seeking updates the count. A **≥** prefix marks an observed lower bound
when skipped ticks can hide contests. The browser retains only current-chunk
scalar prefixes; distant seeks prefer a read-only server prefix query that streams
bounded chunks. When an older running server returns the specific response for a missing counter
route, playback derives the prefix by streaming earlier chunks through
one browser scratch buffer. Seeking continues with the same counts and gap
semantics; no full-run cache or new recording data is created. Missing-route
support is retried when the recording is reopened; other errors are not hidden.
The neighboring **STARVATION** counter counts starvation deaths.

Per-species behavior analysis and per-step telemetry expose contest attempts,
wins/losses, competition energy and deaths when the feature is enabled. The
Metrics dashboard exposes these five recorded per-step fields in its selectors;
missing older telemetry remains unavailable. Fighting
hits are excluded from hunting-hit rates; a challenger receiving a bite is not
counted as an ordinary `eat` decision. As with other events, recordings that skip
steps can omit contests; incomplete counts are not interpolated.

The configuration, body state and RNG already stored in checkpoints are enough
for exact continuation. No extra per-animal reservation or brain trace is saved;
contests finish within their simulation step. Existing replay formats remain
usable with updated readers. Adding `challenge` changes the ordered action
signature, so start fresh or load weights with the same action list. Exact
resume uses the checkpoint's saved configuration; editing a preset does not
retroactively enable contests in an old run.
