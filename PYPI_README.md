# WTF — Wildlife Trial Framework

A configurable ecosystem simulator with independently learning animals, named
species, JSON environments, terrain, rivers, day/night cycles, food webs and
paired reproduction. A bundled JavaScript viewer replays saved experiments
separately from training, without a Node.js build step.

Release **0.1.0.16** includes fourteen neural learners and the non-neural
**General Experience Policy (GEP)**, compact V7 observations and V8 food-web/habitat
observations, optional native C++ execution and optional Linux/NVIDIA CUDA math.
Controllers retain independent model, optimizer and random-stream ownership;
GEP can additionally use bounded shared species cases. These are experimental
models, not evidence of biological realism or guaranteed learning improvement.

## Installation

Requires **Python 3.12 or newer**. The distribution name is
`wtf-wildlife-trial-framework`; import it as `wtf`.

```sh
python3.12 -m venv .venv
# Activate .venv using your platform's shell command.
python -m pip install wtf-wildlife-trial-framework==0.1.0.16
```

The portable wheel needs no compiler and includes presets, terrain maps, schema
and viewer assets. Optional native builds support CPython 3.12–3.13; newer
interpreters use the Python engine. See the
[installation guide](https://sagnik1511.github.io/wtf/installation/).

## Run and inspect

From any writable directory:

```sh
wtf presets
wtf validate ppo
wtf run ppo --runs 1 --steps 200 --seed 100 --progress
wtf view --results results
```

Open http://127.0.0.1:8000 and load a saved recording. Outputs default to the
working directory's `results/`, outside the installed package. The viewer offers
light/dark themes, fullscreen, bounded 4K rendering, agent inspection, recorded
brain activity and a separate saved-brain input playground. **Follow · 2×** keeps
a selected animal within an invisible central 40% area and pans only when it
leaves that area. It changes presentation, not recorded predictions or physics.

`wtf validate --all-presets` checks packaged fresh configurations and referenced
maps before training, without creating worlds, learners or output artifacts.
It does not validate saved models/checkpoints or probe CUDA hardware.

## Learning and ecology

Learners include Q-network, DQN, DDQN, PPO, A2C, REINFORCE, experimental GRPO,
recurrent PPO, QR-DQN, masked PPO, MAPPO, Discrete SAC, TRPO and LSTM PPO, plus
non-neural GEP. Maintained presets use compact observations; food-web presets
can configure selective hunting, food-specific energy/rewards, aquatic and
flying habitats. Optional scent, social consequences and learner-specific
auxiliary prediction extend sensing/learning. Ordinary PPO remains unmasked.
Species, policies, actions and geography are configurable or extensible; see the
[customization handbook](https://sagnik1511.github.io/wtf/customization/).

## Train without playback, then record inference

```sh
wtf run ppo --runs 10 --recording-profile training-only --progress
wtf run results/TRAINING_RUN/environment.json \
  --brains-from results/TRAINING_RUN --mode evaluate --freeze-brains \
  --recording-profile full --runs 1 --progress
```

Replace `TRAINING_RUN` with the training output directory. Training-only retains
metrics, best brains and recovery checkpoints. Frozen inference disables
learning, mutation and birth crossover; offspring copy their same-sex parent's
model. Evaluation records a fresh simulation, not the unrecorded training.
Use `--recording-profile compact` for world playback with sparse inspector data,
or `--record-last-episodes 3` to record only the final three training episodes.
Full configured capture remains the default.

## Optional native and CUDA execution

For a C++17-capable CPython 3.12–3.13 machine, build the optional native engine
from the source distribution:

```sh
WTF_BUILD_ENGINE=1 python -m pip install --force-reinstall --no-cache-dir \
  --no-binary wtf-wildlife-trial-framework \
  wtf-wildlife-trial-framework==0.1.0.16
wtf run ppo --engine cpp --runs 1 --seed 100 --progress
```

The C++ owner runs the built-in world, fourteen neural learners and GEP, episode
initialization/chaining and artifact I/O. Python validates controls, schedules
execution, displays small reports and offers explicit detached queries. Native
CPU models use FP32 parameter storage with FP64 arithmetic. Python remains the
portable default and supports custom Python hooks and legacy FP64 continuation.

Optional CUDA requires a separate supported Linux/NVIDIA toolchain and build.
The established Python CUDA dispatcher and native C++ CUDA integration have
different scopes. Native CUDA accelerates eligible ordinary/masked PPO dense
minibatches without auxiliary heads and DQN/DDQN, including late consequences;
world state, objectives, late gradients, Adam, action inference and artifacts
stay on C++ CPU. Other native learners remain on CPU; an entirely ineligible
population rejects explicit CUDA selection. CUDA speedups
are workload-dependent; see
[build and scope](https://sagnik1511.github.io/wtf/cuda/) and
[measured limits](https://sagnik1511.github.io/wtf/native-cuda-performance/).

Use `wtf --help` or `python -m wtf --help` for the command hub. See the
[documentation](https://sagnik1511.github.io/wtf/),
[artifact compatibility](https://sagnik1511.github.io/wtf/compatibility/) and
[source repository](https://github.com/sagnik1511/wtf) for tutorials, Docker,
configuration definitions, extension guides and saved-data handling.

MIT License. Copyright (c) 2026 Sagnik Roy.
