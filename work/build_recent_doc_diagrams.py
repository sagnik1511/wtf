"""Rebuild recent-feature SVGs; local .mmd files remain ignored authoring caches."""

# Black owns code layout; long literal payloads, URLs and regression names retain
# their exact text.
# pylint: disable=line-too-long


import argparse
import html
import json

from xml.etree import ElementTree as ET

from work.build_doc_diagrams import ASSETS, ROOT, render

FLOWS = {
    "native-cpp-cuda": (
        "Optional CUDA inside the C++ owner",
        "docs/cuda.md",
        "native-c-session-with-optional-cuda-math",
        """flowchart TB
  python["1. Python: validate controls, schedule native batches, report progress"]
  world["2. C++ CPU: world, observations, RNGs and action inference"]
  batch["3. C++ CPU: one independent learner's ready minibatch"]
  forward["4. CUDA: physical dense minibatch forward"]
  objective["5. C++ CPU: late adjustment / gradients, masks, objective and PPO KL gate"]
  backward["6. CUDA: physical dense minibatch backward"]
  update["7. C++ CPU: clipping, Adam and coherent live parameters"]
  consumers["8. C++ CPU: selection, inheritance, XAI and artifacts"]
  python --> world
  world --> batch
  batch --> forward
  forward --> objective
  objective --> backward
  backward --> update
  update --> consumers
""",
    ),
    "runtime-boundaries": (
        "Runtime boundaries",
        "docs/architecture.md",
        "runtime-boundaries",
        """flowchart TB
  config["Environment JSON and CLI options"] --> runner["Python reference runner or optional native CPU owner"]
  runner --> world["World state and physical rules"]
  world -->|Observations and rewards| brains["One private controller per animal"]
  brains -->|Actions| world
  world --> recorder["Engine-owned streaming recorder: Python or C++"]
  recorder --> files["Saved frame chunks and metadata"]
  files --> server["Read-only playback server"]
  server --> viewer["JavaScript board, charts and inspector"]
  server -->|Selected recorded observation| explain["Optional stateless archived-brain analysis"]
  champions -->|Matching saved weights| explain
  explain -->|Activations and local sensitivity| viewer
  runner --> checkpoint["Engine-owned exact checkpoint IO"]
  runner --> champions["Species / sex champion weights"]
""",
    ),
    "native-ppo-episode": (
        "Python boundaries surround a native experiment core",
        "docs/native-engine.md",
        "execution-and-ownership",
        """flowchart TB
  python["Python: validate args/config; schedule calls and display progress"] --> bridge["Explicit native bootstrap or bounded batch call"]
  subgraph native["Native CPU owner; no per-animal Python callbacks"]
    bridge --> files["Native file restore and warm-start model resolution"]
    files --> init["World and private-founder genesis; exact seeds and warm starts"]
    init --> world["Bodies, terrain/current, day/night, food, combat and reproduction"]
    world --> sense["V1-V7 sensed inputs; phase occupancy, visibility, motion and scent"]
    sense --> policy["14 independent learner types; own weights, optimizer, buffers and RNGs"]
    policy --> world
    world --> lifecycle["Visible outcomes and species knowledge; child brains, lineage and champions"]
    policy --> lifecycle
    lifecycle -->|Next episode| init
    lifecycle --> capture["Sampled frames, predictions and activations"]
    capture --> artifacts["Native delta/binary streaming; gzip/XZ chunks; metrics and manifests"]
    lifecycle --> saves["Native checkpoint controller stream; model/config pools; retention"]
  end
  saves --> readers["Existing Python artifact readers"]
  artifacts --> viewer["Unchanged saved-run JavaScript viewer"]
  lifecycle --> query["Explicit detached Python query/import compatibility"]
  query --> inspect["Ordinary analysis tools; edits never mutate native state"]
""",
    ),
    "one-simulation-step": (
        "One simulation step",
        "docs/architecture.md",
        "one-simulation-step",
        """flowchart TB
  act["Private brains choose configured actions from saved observations"] --> move["Resolve movement, swimming and current drift"]
  move --> contest["Optional same-species challenges: damage and priority"]
  contest --> feed["Resolve food consumption, then predator attacks"]
  feed --> cost["Apply effort, decay, starvation and deaths"]
  cost --> birth["Check proximal eligible consenting pairs; place newborn bodies"]
  birth --> finish["Grow resources; update scent and completed outcome evidence"]
  finish --> observe["Build next sensed observations and own feedback"]
  observe --> learn["Update each private learner; initialize independent child brains"]
""",
    ),
    "reproduction-gates": (
        "Reproduction gates",
        "docs/configuration.md",
        "reproduction-gates",
        """flowchart TB
  consent["Both explicitly consent: age-scaled window; rest, safe movement and turns preserve it"] --> pair["Same exact species; opposite sex"]
  pair --> ready["Each parent: mature, healthy, sufficient energy and cooldown complete"]
  ready --> sight["Mutual current sight: each own range, heading field, water credit and wall ray; independent of target top-k"]
  sight --> near["Within proximal radius and allowed dry route"]
  near --> space["Population capacity and free birth cell"]
  space --> birth["Birth body: configured health/energy; charge parent reproduction costs"]
  birth --> child["After parent learning: mix or select parent weights; optional rare child mutation"]
  near -->|Not eligible| fail["No birth; configured failed-attempt feedback and reason"]
  space -->|Unavailable| fail
""",
    ),
    "sensing-decision-loop": (
        "Sensed state and published evidence reach one independent animal's decision",
        "docs/learning/features.md",
        "from-environment-to-decision",
        """flowchart TB
  subgraph sensed["Personally available information; no omniscient hidden routes"]
    visible["Visible targets: range, angle, walls, nearest k"] --> vector["Ordered V7 vector: state, targets, terrain, mating, optional sensory summaries"]
    memory["Optional history: own bounded visual sightings"] --> vector
    scent["Reachable anonymous ground patches"] --> vector
  end
  evidence["Optional local witnesses and published consequences: fresh general default"] -->|Explicit input mode| vector
  subgraph private["One private controller"]
    vector --> model["Own learner: policy or Q network"]
    model --> scores["Final action logits or Q scores"]
    adapter["Private late adapter; fresh V7 default across 14 learners"] --> scores
    scores --> choose["Choose action; physical masks only where configured"]
  end
  evidence -->|Default V7 late mode| adapter
  choose --> outcome["World resolves action: physics, eligibility, own reward and visible outcomes"]
  outcome --> ownlearn["Own learner updates from own experience"]
  outcome --> tables["Completed outcome windows update species counts under publication schedule"]
""",
    ),
    "scent-patch-selection": (
        "Anonymous scent is reduced from reachable ground patches to a four-value bearing",
        "docs/learning/memory-and-scent.md",
        "scent-deposit-fade-choose-a-patch",
        """flowchart TB
  field["World field: latest timestamp per cell and internal species/sex group"] --> fade["Fade each deposit: max(0, 1 - age / lifetime)"]
  fade --> reach["Reachable dry cells within cardinal-step radius; exclude observer cell"]
  reach --> a["Example A: NE, groups 0.75 and 0.50; strength 1.00, freshness 0.75"]
  reach --> b["Example B: W, one group 0.875; strength and freshness 0.875"]
  a --> rank["Rank strength, freshness, squared distance, stable cell order"]
  b --> rank
  rank --> selected["A wins by strength; no source identity or route is returned"]
  selected --> body["Facing north: unit forward/right bearing to NE"]
  body --> four["V7 input: [0.7071, 0.7071, 1.00, 0.75]"]
  reach -->|No eligible patch| zero["Four zeros; no fabricated target direction"]
""",
    ),
    "consequence-episode-clock": (
        "Outcome windows, publication and private neural learning have separate clocks",
        "docs/learning/consequence-pipeline.md",
        "continuous-versus-episode-publication",
        """flowchart TB
  action["Action at tick t; save physical context and open bounded outcome window"] --> immediate["Own reward and next observation; private learner follows its normal cadence"]
  action --> window["Collect harm, feeding and birth labels through horizon or death"]
  window --> closed["Completed window: update exact-species context and action counts"]
  closed --> mode{"Publication schedule?"}
  mode -->|Continuous| published["Published rows; later observations can read completed evidence"]
  mode -->|Episode| staged["Staged rows; current episode still reads prior published snapshot"]
  staged --> boundary["Before next training episode: publish staged context and general totals together"]
  boundary --> published
  published --> saved["Snapshot evidence in each animal's observation and rollout"]
  saved --> learn["Default late routing or explicit input mode; private updates use saved evidence"]
  action --> unfinished["Living animal at time limit: incomplete windows discarded on new world"]
""",
    ),
    "v7-late-consequence": (
        "V7 keeps physical inputs and saved consequence evidence on separate private prediction routes",
        "docs/observations.md",
        "opt-in-late-consequence-policy",
        """flowchart TB
  world["Current sensed state; optional personal history"] --> physical["Physical/sensory prefix: state, targets, terrain, mates and scent"]
  physical --> network["Own main network; evidence excluded from physical trunk"]
  network --> base["Base action logits or Q scores; physical critics remain separate"]
  knowledge["Published exact-species knowledge; optional local witnesses"] --> evidence["Complete observation also stores evidence tail; replay keeps both blocks"]
  evidence --> adapter["Own learned adapter: confidence-weighted outcome rates and own needs"]
  physical -->|Hunger, health deficit, readiness| adapter
  adapter --> residual["Bounded residual per action; unknown evidence is neutral"]
  base --> final["Final action score = base + residual"]
  residual --> final
  final --> categorical["Categorical learners: final probabilities; masked PPO masks last"]
  final --> q["Value learners: adjusted Q; QR shifts every quantile of an action"]
  categorical --> samples["Private rollout/replay keeps the original evidence snapshot"]
  q --> samples
  samples --> objective["Train the final prediction: actor loss, TD/quantile loss or trust-region objective"]
  objective --> ownership["Private adapter and optimizer; Q target copies; frozen GRPO reference; TRPO constrained parameters"]
  ownership --> stored["Champion stores private weights; recovery also stores training state and RNG"]
""",
    ),
    "v6-coefficient-reuse": (
        "Exact V6 coefficient reuse with independent private learning",
        "docs/performance.md",
        "v6-semantic-encoding-and-auxiliary-work",
        """flowchart TB
  sensed["Current canonical V5 sensed values"] --> plan["Immutable plan: offsets and zero basis; 128 layouts"]
  plan --> scalar["Scalar coefficients: value + knots + signed zero; LRU 4096"]
  plan --> angle["Bearing coefficients: forward + right; LRU 2048"]
  scalar --> own["Fresh exact V6 observation container for each animal"]
  angle --> own
  own --> policy["Own rollout, actor/critic, optimizer and RNG remain private"]
  own --> confidence{"Published consequence confidence?"}
  confidence -->|Zero| skip["Same zero auxiliary loss; skip decode and masked copy"]
  confidence -->|Nonzero| decode["Indexed tail decode; reconstruction LRU 4096"]
  decode --> auxiliary["Own auxiliary head; exclude all consequence input channels"]
  auxiliary --> gate["Same gradient order and PPO KL gate"]
  policy --> gate
  gate --> artifacts["Same model state and compressed replay; no format change"]
""",
    ),
    "collective-auxiliary": (
        "Shared physical evidence, durable totals and independent PPO outcome heads",
        "docs/social-learning.md",
        "auxiliary-outcome-prediction-for-private-ppo-brains",
        """flowchart TB
  subgraph species["One exact species: shared outcome counts, no policy parameters"]
    evidence["Finished physical-outcome windows"] --> contexts["Bounded LRU: context rows"]
    evidence --> totals["Persistent totals: 12 actions x 4 counts; not evicted"]
    contexts --> publication["Published context and general estimates; episode gate when configured"]
    totals --> publication
  end
  subgraph animal["One animal: private weights, buffers, Adam and RNG; another animal owns another copy"]
    own["Own observation and on-policy action/reward/log probability"] --> rollout["Own PPO rollout, GAE and clipped objective"]
    rollout --> kl{"Minibatch passes KL gate?"}
    kl -->|No| skip["Skip both updates; clear rollout as usual"]
    own --> strip["Auxiliary inputs: zero every consequence-estimate field"]
    strip --> prediction["Own hidden trunk plus private 36-output outcome head"]
    prediction --> loss["Confidence-weighted physical-outcome prediction loss"]
    kl -->|Yes| loss
    publication -->|Own saved sample targets| loss
    loss --> commit["Accepted commit: own PPO gradients plus auxiliary trunk gradients; private head Adam"]
    commit --> policy["Own actor/critic outputs for future decisions"]
    commit --> storage["Champion: policy + head weights; checkpoint also stores both optimizers and RNG"]
  end
""",
    ),
    "cuda-dqn-dataflow": (
        "DQN and DDQN: reducing host work and GPU memory traffic",
        "docs/cuda.md",
        "where-the-cuda-path-saves-work",
        """flowchart TB
  subgraph before["Original CUDA offload"]
    b_action["GPU action evaluation every world step"] --> b_sample["CPU samples each animal's private replay"]
    b_sample --> b_pack["CPU rebuilds buffers and scans every weight"]
    b_pack --> b_copy["Upload online and target weights for every batch"]
    b_copy --> b_compute["GPU: one thread per neuron; save full parameter gradient per sample"]
    b_compute --> b_reduce["GPU reduces sample gradients; copies batch gradients to CPU"]
    b_reduce --> b_adam["CPU clips gradients, runs Adam and synchronizes targets"]
  end
  subgraph after["Revised DQN / DDQN; automatic inference"]
    a_action["CPU native action evaluation; no per-step GPU inference call"] --> a_sample["CPU samples private replay; same cadence and batch size"]
    a_sample --> a_stage["Reuse staging buffers; native exact-content cache check"]
    a_stage --> a_changed{"Weights, targets or Adam state changed?"}
    a_changed -->|Changed component| a_copy["Upload only changed private state buffers"]
    a_changed -->|Unchanged| a_cached["Reuse that buffer already on GPU"]
    a_copy --> a_compute["GPU warps cooperate on contiguous weights; save activations and deltas"]
    a_cached --> a_compute
    a_compute --> a_reduce["GPU reduces to one gradient per animal; keeps it on device"]
    a_reduce --> a_adam["GPU clipping, private Adam and scheduled target updates"]
    a_adam --> a_publish["Bulk publish CPU weights, Adam snapshots and loss; existing selection, births and checkpoints"]
  end
""",
    ),
    "cuda-ppo-residency": (
        "PPO and masked PPO: private state stays on GPU across minibatches",
        "docs/cuda.md",
        "ppo-state-residency-and-publication",
        """flowchart TB
  subgraph host["CPU: biology, private schedules and published models"]
    world["World, native action evaluation, private rollouts and GAE"] --> schedule["Group ready brains; private RNG selects each animal's minibatches"]
    reports["Read small per-round metrics; continue active animals or stop each independently"] --> publish["After all rounds: publish coherent weights and Adam snapshots"]
    publish --> consumers["Champions, child inheritance, diagnostics and checkpoints"]
  end
  subgraph device["GPU: repeated minibatches with private resident state"]
    resident["Separate weights and Adam slots per animal; initial upload once"] --> loss["Forward, clipped loss, backward and compact gradient reduction"]
    loss --> gate{"This animal exceeds its KL cap?"}
    gate -->|No| update["Clip gradients; Adam updates only this animal's GPU slots"]
    gate -->|Yes| reject["Skip update; keep its weights and moments"]
  end
  schedule -->|Initial weights and Adam state| resident
  schedule -->|Each round: selected inputs and masks| loss
  update -->|Small acceptance and metric report| reports
  reject -->|Stopped flag; others continue| reports
  resident -->|Updated weights and Adam state once at completion| publish
""",
    ),
    "top-k-observation-pipeline": (
        "Top-k observation pipeline",
        "docs/observations.md",
        "visible-target-slots",
        """flowchart TB
  area["Species sight radius and water extension"] --> visible["Filter by range, field of view and wall visibility"]
  visible --> slots["Nearest k in each category; relative coordinates and explicit presence"]
  slots --> vector["Pack the selected version; fixed width for its complete contract"]
  extras["Own state, terrain, mating; configured memory/scent and consequence evidence"] --> vector
  vector --> sizes["Current V7 PPO: prey k=3 has 104 inputs; predator k=10 has 155; H=0, blended scent and general consequences"]
  sizes --> brain["One private animal brain"]
  brain --> action["Choose this animal's next action"]
""",
    ),
    "inspector-current-and-sampled": (
        "Inspector: current and sampled state",
        "docs/recording.md",
        "visual-agent-inspector",
        """flowchart TB
  chunk["Decode the requested replay chunk"] --> body["Current body and static map at step t"]
  body --> sight["Current sight overlay and body fields labelled t"]
  chunk --> sample["Diagnostic sample s at or before t: saved inputs and scores"]
  sample --> panel["Radar, input gauges and action bars labelled s"]
  sample --> history["At most 64 selected-agent score vectors"]
  history --> dots["Prediction dots; discard future points on backward seek"]
""",
    ),
    "champion-chaining-between-runs": (
        "Champion chaining between runs",
        "docs/brain-library.md",
        "champion-chaining-between-runs",
        """flowchart TB
  learned["Private animals learn during a completed run"] --> compare["Compare within each species / sex / criterion"]
  incumbent["Best observed record so far; known typed warm starts seed it"] --> compare
  compare --> better{"Full rank strictly higher?"}
  better -->|Yes| replace["Retain the new snapshot and its provenance"]
  better -->|No or exact tie| keep["Keep incumbent weights, artifact ID and model generation"]
  replace --> archive["Write small run index; reuse identical binary weights"]
  keep --> archive
  archive --> selected["Choose the configured criterion for each species / sex"]
  selected --> next["Next world: independent bodies and fresh training state"]
  original["Original starting weights"] -->|No-chain mode| next
""",
    ),
    "shared-champion-weights": (
        "Shared champion weight storage",
        "docs/binary-storage.md",
        "champion-storage-measurement",
        """flowchart TB
  snapshot["Champion snapshot: signature, precision and parameters"] --> encode["Encode exact typed binary values"]
  encode --> hash["SHA-256 of the uncompressed model record"]
  hash --> exists{"Model blob already stored?"}
  exists -->|Yes| reuse["Reuse its relative reference; write no weight bytes"]
  exists -->|No| write["Write one compressed binary/XZ blob"]
  reuse --> pool["Shared champions/models pool"]
  write --> pool
  pool --> metadata["Small per-run JSON artifacts and index"]
  config["One JSON file per distinct configuration in that generation"] --> metadata
  metadata --> load["Validate hash, signature and shape; initialize private brains"]
""",
    ),
    "early-stopping-patience": (
        "Early-stopping patience",
        "docs/running.md",
        "stop-on-performance-plateaus",
        """flowchart TB
  baseline["Baseline: first completed run or a known warm-start rank"] --> finish["Finish the next whole training run"]
  finish --> watch["Check selected criteria for monitored species and both sexes"]
  watch --> improved{"Any monitored rank improved?"}
  improved -->|Yes| reset["Reset stagnant-run counter to zero"]
  improved -->|No or exact tie| count["Increment stagnant-run counter"]
  reset --> limit{"Patience K reached?"}
  count --> limit
  limit -->|No| next["Continue unless the configured run cap is reached"]
  limit -->|Yes| stop["Save this run, stop reason and final checkpoint; do not start another"]
  state["Checkpoint keeps ranks and counter"] -->|Resume| finish
""",
    ),
}


def inspector_example():
    """Controlled geometry and actual top-k inputs; invented, labelled scores."""

    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-branches
    # pylint: disable=too-many-locals
    # pylint: disable=too-many-statements
    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel
    # This internal collaborator intentionally inspects the owning component's private
    # state.
    # pylint: disable=protected-access

    from wtf.config import load
    from wtf.simulation.world import Animal, Resource, World

    c = load(ROOT / "environments/river_crossing_strong_predator.json")
    rows = [
        "".join(
            "~" if 10 <= x <= 12 else "#" if x == 5 and 3 <= y <= 6 else "."
            for x in range(21)
        )
        for y in range(14)
    ]
    c["world"].update(width=21, height=14)
    c["terrain"] = {
        "map_version": 1,
        "name": "Inspector example",
        "width": 21,
        "height": 14,
        "rows": rows,
        "legend": {
            ".": {},
            "#": {"blocked": True},
            "~": {"water_depth": 1, "flow": [0, 0.4]},
        },
    }
    c["resources"]["patch_count"] = 0
    for b in c["brains"].values():
        b.update(observation_version=7, observation_top_k=4)
    for s in c["species"].values():
        s["body"].update(vision_radius=4, water_vision_bonus=3)
    w = World(c, 100)
    w.animals = {
        0: Animal(0, "predator", 6, 7, 1, 80, 55),
        1: Animal(1, "prey", 8, 5, 0, 60, 30),
        2: Animal(2, "prey", 9, 9, 0, 60, 30),
        3: Animal(3, "prey", 14, 7, 0, 60, 30),
        4: Animal(4, "predator", 3, 9, 0, 80, 55),
    }
    w.resources = {
        (x, y): Resource(x, y, 1) for x, y in ((6, 7), (8, 6), (7, 9), (14, 9))
    }
    old = w.observe_all()[0]
    w.animals[0].x = 7
    w._observation_context()
    actor = w.animals[0]
    visible = []
    for y in range(14):
        for x in range(21):
            allowed = 4 + min(3, w._water_sight_cells(actor.position, (x, y)))
            if (x - actor.x) ** 2 + (y - actor.y) ** 2 <= allowed**2 and w.visible(
                actor.position, (x, y)
            ):
                visible.append((x, y))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="700" viewBox="0 0 1040 700" role="img" aria-labelledby="title description">',
        '<title id="title">Agent inspector: current sight and sampled inputs</title>',
        '<desc id="description">Illustration, not an experiment result. The board uses current step 120 geometry; the radar uses genuine top-k features from a controlled earlier pose. Action probabilities are illustrative.</desc>',
        "<style>text{font-family:Arial,sans-serif;fill:#e6edf3}.muted{fill:#a4b5c5}</style>",
    ]

    def rect(x, y, width, height, fill, stroke=None, r=0):

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-arguments
        # pylint: disable=too-many-positional-arguments

        parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{r}" fill="{fill}"'
            + (f' stroke="{stroke}"' if stroke else "")
            + "/>"
        )

    def text(x, y, label, size=15, color=None):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}"'
            + (f' style="fill:{color}"' if color else "")
            + f">{html.escape(str(label))}</text>"
        )

    def circle(x, y, r, fill, stroke=None, dash=None):

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-arguments
        # pylint: disable=too-many-positional-arguments

        parts.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"'
            + (f' stroke="{stroke}"' if stroke else "")
            + (f' stroke-dasharray="{dash}"' if dash else "")
            + "/>"
        )

    rect(0, 0, 1040, 700, "#0b1118")
    text(26, 42, "Agent inspector: two clocks, one replay", 27)
    text(
        26,
        72,
        "Illustration • controlled inputs and example probabilities, not a captured experiment",
        15,
        "#a4b5c5",
    )
    text(26, 114, "BOARD • CURRENT FRAME 120", 16, "#8ac8ff")
    ox, oy, cell = 26, 132, 22
    rect(ox - 1, oy - 1, 464, 310, "#101a22", "#415569", 5)
    for y in range(14):
        for x in range(21):
            fill = (
                "#245d86"
                if 10 <= x <= 12
                else "#3a4b5c" if (x, y) in w.obstacles else "#101a22"
            )
            rect(ox + x * cell, oy + y * cell, cell - 1, cell - 1, fill)
    for x, y in visible:
        rect(ox + x * cell + 1, oy + y * cell + 1, cell - 3, cell - 3, "#254252")
    for x, y in w.resources:
        rect(ox + x * cell + 7, oy + y * cell + 7, 8, 8, "#a2c76b")
    for a in w.animals.values():
        x, y = ox + (a.x + 0.5) * cell, oy + (a.y + 0.5) * cell
        if a.species == "prey":
            circle(x, y, 5, "#7de2bd")
        else:
            parts.append(
                f'<path d="M{x},{y-7} L{x+6},{y+5} L{x-6},{y+5} Z" fill="'
                + ("#ffffff" if a.id == 0 else "#ff9a77")
                + f'" transform="rotate({a.heading*90} {x} {y})"/>'
            )
        if a.id == 0:
            circle(x, y, 10, "none", "#8ac8ff")
    text(26, 475, "Blue tiles: legal sight from the current position.", 15, "#8ac8ff")
    text(26, 501, "Walls occlude; river cells can extend the range.", 15, "#a4b5c5")
    text(26, 541, "The selected predator has moved since its last sample.", 14)
    text(26, 568, "A target visible now may be absent from the old radar.", 14)
    text(26, 612, "Other animals on the board remain visible to you;", 14, "#a4b5c5")
    text(26, 635, "the highlighted area shows what the animal can see.", 14, "#a4b5c5")
    rect(512, 105, 502, 548, "#111c27", "#415569", 8)
    text(532, 138, "INSPECTOR • RECORDED SAMPLE 110", 16, "#8ac8ff")
    text(532, 162, f"Version 7 • k=4 • {len(old)} inputs", 14, "#a4b5c5")
    cx, cy, r = 654, 279, 93
    circle(cx, cy, r, "#0b131c", "#415569")
    circle(cx, cy, r * 4 / 7, "none", "#8ac8ff", "4 5")
    parts.append(
        f'<path d="M{cx-r},{cy} H{cx+r} M{cx},{cy-r} V{cy+r}" stroke="#263341"/>'
    )
    text(cx - 5, cy - r - 9, "N", 12, "#a4b5c5")
    for i, (category, color) in enumerate(
        (("food", "#a2c76b"), ("prey", "#7de2bd"), ("predator", "#ff9a77"))
    ):
        count = 0
        for slot in range(4):
            forward, right, present = old[
                8 + 12 * i + 3 * slot : 11 + 12 * i + 3 * slot
            ]
            hx, hy = old[2:4]
            dx, dy = forward * hx - right * hy, forward * hy + right * hx
            if not present:
                continue
            count += 1
            x, y = cx + dx * r, cy + dy * r
            if category == "food":
                rect(x - 3, y - 3, 6, 6, color)
            else:
                circle(x, y, 4, color)
        text(785, 218 + i * 27, f"{category.title()}: {count}/4", 15, color)
    parts.append(f'<path d="M{cx},{cy} h17" stroke="#fff" stroke-width="2"/>')
    circle(cx, cy, 3, "#fff")
    text(785, 318, "Energy 67%", 14, "#a4b5c5")
    text(785, 343, "Health 100%", 14, "#a4b5c5")
    text(532, 401, "Action probabilities • example values", 17)
    values = (0.18, 0.09, 0.08, 0.07, 0.38, 0.12, 0.08)
    colors = (
        "#8ac8ff",
        "#c6a5ff",
        "#ffbd75",
        "#a1c8b0",
        "#7de2bd",
        "#ff9aab",
        "#e1d17c",
    )
    for i, (action, value, color) in enumerate(
        zip(
            (
                "Move forward",
                "Turn left",
                "Turn right",
                "Rest",
                "Attack",
                "Swim",
                "Reproduce",
            ),
            values,
            colors,
        )
    ):
        y = 422 + i * 28
        text(532, y + 12, action, 14)
        rect(656, y, 270, 12, "#0b131c", "#415569", 2)
        rect(657, y + 1, 268 * value, 10, color, r=1)
        if value == max(values):
            rect(653, y - 3, 276, 18, "none", "#e6edf3", 3)
        text(942, y + 12, f"{value:.0%}", 14)
    text(
        26,
        681,
        "Dots are recorded target slots, not every visible entity. Probabilities describe preferences, not guaranteed actions.",
        14,
        "#a4b5c5",
    )
    parts.append("</svg>")
    parts.insert(
        1,
        "<style>"
        + (ROOT / "docs/assets/viewer/theme-palette.css").read_text()
        + "</style>",
    )
    return "\n".join(parts) + "\n"


def main():
    """Parse command-line options and run the requested operation."""

    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-locals

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--only",
        action="append",
        choices=sorted(FLOWS),
        help="Regenerate/check only named flows; omit the inspector illustration",
    )
    args = parser.parse_args()
    manifest_path = ASSETS / "manifest.json"
    entries = json.loads(manifest_path.read_text())
    selected = {
        name: flow for name, flow in FLOWS.items() if not args.only or name in args.only
    }
    for name, (title, document, anchor, source) in selected.items():
        image, nodes, edges = render(source, title, document)
        entry = {
            "title": title,
            "document": document,
            "anchor": anchor,
            "source": name + ".mmd",
            "asset": name + ".svg",
            "nodes": nodes,
            "edges": edges,
        }
        target = ASSETS / entry["asset"]
        found = next(
            (i for i, e in enumerate(entries) if e["asset"] == entry["asset"]), None
        )
        if args.check:
            assert target.read_text() == image, target
            assert found is not None and entries[found] == entry, entry
        else:
            (ASSETS / entry["source"]).write_text(source)
            target.write_text(image)
            if found is None:
                entries.append(entry)
            else:
                entries[found] = entry
    if args.only is None:
        example = ROOT / "docs/assets/inspector/inspector-example.svg"
        illustration = inspector_example()
        ET.fromstring(illustration)
        if args.check:
            assert example.read_text() == illustration, example
        else:
            example.parent.mkdir(parents=True, exist_ok=True)
            example.write_text(illustration)
    if not args.check:
        manifest_path.write_text(json.dumps(entries, indent=2) + "\n")
    print(
        ("Checked" if args.check else "Rendered")
        + f" {len(selected)} flow diagrams"
        + (" and one inspector illustration." if args.only is None else ".")
    )


if __name__ == "__main__":
    main()
