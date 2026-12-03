# Experimental CUDA training

[Performance](performance.md) · [Installation](installation.md) · [Running experiments](running.md)

CPU remains the default. Two source execution paths can use the optional
Linux/NVIDIA library: the established Python CUDA dispatcher and the new native
C++ session integration described below. Both keep animal parameters, optimizer
state, replay sampling and RNG ownership independent. The historical T4 results
in the established-Python section describe that execution path. Separate
[native C++ T4 measurements and tuning decisions](native-cuda-performance.md) now
cover real NVIDIA compilation/execution, the FP64 correctness gate, matched
CPU/CUDA throughput and profiling. Longer CPU/GPU checkpoint hashes differ;
these measurements do not establish bitwise-equivalent continuation.

The initial T4
prototype was slower than the Python CPU path with native arithmetic kernels; the revised backend adds optional FP32,
cooperative dense kernels, smaller gradient storage, complete PPO training
updates and optional device-resident DQN/DDQN optimizers. The preceding ABI-2
implementation and ABI-3 optimizer revision were measured on Kaggle with Tesla T4 ×2
available, using one GPU per process. V3 numerical hardware-test output remains
unverified here. CPU-oracle tests are not GPU execution evidence.

## Native C++ session with optional CUDA math

Select `--engine cpp --device cuda` to keep the simulation/training owner in C++
and offload eligible dense physical-network minibatch forward/backward work.
Python validates controls, schedules bounded calls and reports progress; it is
not invoked per animal or step. Native CUDA selection supports training only;
evaluation/random modes use CPU. Real T4 measurements show scoped native CUDA
gains; see [throughput, memory and correctness limits](native-cuda-performance.md).
CPU-oracle transport tests remain separate from real-device evidence.

![C++ session owns world, private state, objectives and artifacts; optional GPU performs physical-network minibatch forward and backward between CPU stages](assets/diagrams/native-cpp-cuda.svg)

[Open the architecture diagram](assets/diagrams/native-cpp-cuda.svg). The linear
path depicts an eligible update; a rejected PPO KL gate stops the update before
GPU backward. The runtime backend handle and bounded workspace LRU stay with
the session across native replacements; they are not extra model state or a
feedback edge in the diagram.

| Native learner/configuration | CUDA work | C++ CPU work |
| --- | --- | --- |
| Ordinary PPO / masked PPO without an auxiliary consequence head | Physical dense forward/backward for that learner's minibatch | Rollouts/GAE, shuffle RNG, objectives/masks, late evidence and residual gradients, joint KL gate, clipping/Adam, action inference |
| DQN / DDQN, including late consequence adapters | Physical dense minibatch forward/backward | Private replay/RNG, TD targets and masks, late feature/residual gradients, target/adapter synchronization, clipping/Adam, action inference |
| Auxiliary PPO, MAPPO and every other learner | No native CUDA offload in this stage | Existing native CPU learner |

A mixed population keeps ineligible learners on native CPU. An entirely
ineligible population rejects explicit CUDA selection. This is **per-learner
minibatch** acceleration; it does not batch independent animals together or
share their weights. Existing late-adapter computations stay on C++ CPU; the
GPU receives physical-network inputs/deltas rather than silently skipping the
adjustment. FP64 is the default GPU arithmetic; optional FP32 changes numerical
behavior. Normal CPU parameter/optimizer storage is unchanged.

The CPU arrays are authoritative before champion selection, inheritance, XAI,
checkpointing and recording. World physics, observations, action inference,
objectives, late residuals, target management and accepted optimizer updates
stay in C++; the GPU owns only transient workspaces and copies. A bounded runtime
LRU/backend handle survives native next-run and artifact-session replacement,
but it is never serialized. Restoring a checkpoint starts with CPU execution
until CUDA is explicitly selected again. RNGs and private learner state never
become shared model state.

### Build and run the native GPU path

On the Linux/NVIDIA machine, build both components from the same source checkout:

```sh
.venv/bin/python -m work.build_native_engine
.venv/bin/python -m wtf.native.cuda_build
.venv/bin/python -m wtf run ppo --engine cpp --device cuda \
  --cuda-precision fp64 --cuda-optimizer cpu --cuda-inference cpu \
  --runs 1 --steps 1000 --seed 100 --progress
```

The maintained ordinary PPO preset has no auxiliary consequence head. Custom
PPO configurations must meet the table's eligibility rules. No CUDA compiler is
needed to build/use the CPU-only C++ engine; the optional kernel build requires
an appropriate NVIDIA toolchain/runtime on the target machine. Rebuild both
from the updated source tree and restart Python processes before measuring.
The original native integration is commit `7d41666`; current contiguous-output/
pinned-staging builds additionally require the matching new source and native
host CUDA API 2. A previously published package or older checkout is insufficient.

New `_cuda_dqn.so` builds export supplemental **dense ABI 2** for native C++;
the established Python **CUDA ABI 3** remains separate and unchanged. Native host
CUDA API 2 accepts dense ABI 1 for baseline/rollback and ABI 2 for current staging.
Old native hosts reject ABI 2, so rebuild the host and library together. A library
with only Python ABI 3 is insufficient for native session dispatch.
Native Adam must use `--cuda-optimizer cpu`; `--cuda-inference auto` or `cpu`
keeps actions on CPU. Explicit native GPU Adam or `--cuda-inference cuda` is
rejected. `--cuda-batch-agents` controls Python dispatch only; nondefault values
are rejected for native execution. Native optimizer omission resolves to CPU;
Python CUDA omission retains its existing CUDA optimizer default.

The Python API exposes transient selection through
`NativeExperiment.set_training_device(...)` and small counters through
`training_device_status()`. An optional library path supports tests/custom
builds. A test-only CPU oracle can implement the dense ABI and report
`actual_cuda: false`; it is not a fallback GPU benchmark. Real GPU evidence
requires `actual_cuda` plus nonzero forward/backward call counters. Workspace
stats exclude driver/context memory and are not total GPU-memory measurements.

### Contiguous outputs and pinned staging

Current dense ABI 2 writes final outputs as a contiguous device array while
retaining the existing activation tape for backward and exact-content reuse.
The final-layer operation/reduction order is unchanged. Downloads use ordinary
synchronous `cudaMemcpy` from this output array rather than strided
`cudaMemcpy2D`. Parameters, observations and output deltas upload through one
reusable pinned host buffer; outputs and gradients download through a second.
FP32 conversion uses these buffers instead of repeatedly resizing the previous
pageable conversion scratch vector.

| Buffer | Owner and reuse | Accounted payload |
| --- | --- | --- |
| Contiguous final outputs | Device workspace; final layer writes alongside the unchanged tape; reused on valid tape hits | `B × O × R` extra device bytes |
| Upload staging | One `cudaHostAllocDefault` buffer per workspace, reused sequentially for FP32 parameters, inputs and deltas | `U = max(4P, B × I × R, B × O × R)` requested host bytes |
| Download staging | One pinned host buffer per workspace, reused for outputs and gradients before copying/widening to CPU arrays | `D = max(P × R, B × O × R)` requested host bytes |

Here `B` is one animal's minibatch size, `I/O` are physical-network input/output
widths, `P` counts all weights and biases, and `R` is 8 for FP64 arithmetic or 4
for optional FP32. Parameter storage remains FP32. Extra device outputs and
`U + D` requested pinned bytes are included in the combined workspace budget,
alongside existing host/device buffers. Pinned buffers are allocated at workspace
creation, not each update, and released by eviction/destruction. Partial
allocation failure frees completed allocations and raises; there is no silent
pageable fallback.

This does not change asynchronous scheduling: transfers remain synchronous,
CPU Adam/late objectives/inference and independent learner ownership remain as
above. Pinned staging adds host copies and locked-memory pressure; it does not
establish lower RSS, VRAM or latency. Requested payload accounting excludes
allocator, page-granularity, driver and context overhead, so the budget is not a
total process-RAM/VRAM cap. Extra buffers can cause earlier eviction or rejection
at a tight budget. The 64-entry cache limit and 128-thread launch remain unchanged.

`training_device_status()` adds `contiguous_outputs`, `pinned_staging`, live
`pinned_staging_bytes` and `peak_pinned_staging_bytes`, and reports the actual
selected `dense_abi_version`. The pinned quantities are gauges/peaks, not
additive counters. Capabilities can also be reported by an explicit CPU oracle;
`actual_cuda` plus executed device work is still required for GPU evidence.

The measured T4 tables in [native CUDA performance](native-cuda-performance.md)
are the **pre-staging ABI-1 baseline** at `7d41666`. ABI-2 NVIDIA compilation,
exact before/after device state and speed/RAM behavior remain to be measured.
Removing a `cudaMemcpy2D` row can move the same blocking wait into `cudaMemcpy`;
only a matched complete-loop comparison can establish a benefit.

### Compare staging libraries on Kaggle

Build a legacy library from the frozen baseline without changing the checkout,
then build the new library separately. Run from the updated source root on the
NVIDIA machine with Python 3.12–3.13 and the native build dependencies installed:

```sh
mkdir -p .cache/cuda-staging/before-src
git archive 7d41666 \
  wtf/native/_cuda_dqn.cu \
  wtf/native/_cuda_dense.h \
  wtf/native/_cuda_dense_abi.h \
  | tar -x -C .cache/cuda-staging/before-src

nvcc -std=c++17 -O3 --shared -Xcompiler -fPIC --fmad=false -arch=native \
  .cache/cuda-staging/before-src/wtf/native/_cuda_dqn.cu \
  -o .cache/cuda-staging/before.so

python -m work.build_native_engine
python -m wtf.native.cuda_build --arch native \
  --output .cache/cuda-staging/after.so

CUDA_VISIBLE_DEVICES=0 \
WTF_CUDA_LIBRARY="$PWD/.cache/cuda-staging/after.so" \
WTF_CUDA_BEFORE_LIBRARY="$PWD/.cache/cuda-staging/before.so" \
WTF_TEST_NATIVE_CUDA=1 \
  python -m unittest tests.test_cpp_cuda.NativeCudaHardwareTests -v

CUDA_VISIBLE_DEVICES=0 python -m work.benchmark_cuda_staging \
  --before-library .cache/cuda-staging/before.so \
  --after-library .cache/cuda-staging/after.so \
  --algorithms ppo maskable_ppo dqn ddqn \
  --precisions fp64 fp32 --steps 1000 --warmup 128 \
  --hidden 64 64 32 --seeds 100 101 102 --repeats 1 --late on \
  --workspace-mb 256 --output .cache/cuda-staging/comparison.json
```

Both timing arms use the **same newly rebuilt C++ host**; only the selected
library changes. The helper validates all requested configurations and both
library ABIs before long runs, alternates arm order, checks real timed GPU
forward/backward work, verifies budget accounting/pinned staging and compares
complete checkpoint hashes. A speedup is printed only with positive matched
work and exact old/new GPU state. FP64 and FP32 are reported separately; this
is not a new CPU-versus-GPU equivalence claim. The hardware class also compares
the original short FP64 CPU/GPU fixture and, when `WTF_CUDA_BEFORE_LIBRARY` is
set, all 16 learner × late-route × precision old/new combinations exactly.

The report prints timing, host RSS, workspace/pinned peaks and evictions; only
the optional small benchmark JSON is saved, not replays or model artifacts.
Memory peaks include warm-up; loop time excludes warm-up and initialization.
Nsight/NVML runs remain separate diagnostics. Building `after.so` does not replace
the package's default `_cuda_dqn.so`: keep `WTF_CUDA_LIBRARY` explicit, or rebuild
without `--output` when deliberately adopting the current source build.

### Compare C++ CPU against C++ CUDA

Use the native benchmark rather than reusing the historical Python timings:

```sh
.venv/bin/python -m work.benchmark_cpp_cuda \
  --algorithms ppo maskable_ppo dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 128 --hidden 64 64 32 \
  --seeds 100 101 102 --repeats 1 --late on --cuda-precision fp64
```

Repeat separately with `--late off` to isolate that route, keeping the remaining
options fixed. This compares complete routing choices, including input shape
and workload changes; it does not isolate adapter cost. The helper prepares
supported ordinary/masked PPO configurations
without auxiliary heads. Each fresh-process pair uses the C++ owner for both
devices, alternates order and prints completed steps/updates, elapsed native loop
time, host peak RAM, device/workspace counters and a checkpoint digest comparison.
It separately reports timed steps and timed forward/backward calls, so warm-up
activity cannot be mistaken for useful GPU work in the measured segment.
Paired execution order alternates across the complete seed/repeat sequence.
`--cuda-profile` is diagnostic only: profiled runs retain timings/counters but
do not produce headline speedup ratios.
With these flags the total budget is 1,000 steps, of which 128 warm up and 872
are timed if the episode runs to its budget. Initialization, warm-up and
artifact IO are excluded from that loop timer; no recordings/checkpoints/champions
are written. Optional `--output` retains the report as well as printed results.

CUDA results require executed real forward **and** backward work. For the
explicit manual device correctness gate, run this on the NVIDIA host after
building the updated engine and library:

```sh
WTF_TEST_NATIVE_CUDA=1 .venv/bin/python -m unittest \
  tests.test_cpp_cuda.NativeCudaHardwareTests -v
```

That opt-in class covers all four native GPU learner families with late routing
on and off and rejects a CPU oracle as hardware evidence. Ordinary local tests
use an explicitly loaded dense-ABI CPU oracle (`actual_cuda: false`) to check
transport, scheduling, masks/KL decisions, terminal updates, newborn/next-run
ownership and logical/artifact parity. Host emulation also exercises 18 kernel
shape/batch/precision cases for arithmetic and indexing; neither method validates
NVCC compilation, NVIDIA execution or performance. The pre-staging ABI-1 FP64 gate
passed on a T4 for all four learners with both late routes. Current ABI-2
NVIDIA execution and its additional exact old/new gate remain unverified until
rerun on the target device. The prior short-run tolerances and longer-run hash
mismatches are documented in the
[native measurement reference](native-cuda-performance.md#timing-and-correctness-scope).

Matched work
counts and exact checkpoint equality are reported separately: equal counts do
not establish identical trajectories, and even FP64 GPU arithmetic may round
differently. FP32 is an independent numerical comparison, not an assumed exact
speed toggle. Small networks/minibatches may lose time to transfers/launches.
Use the [measured native comparison](native-cuda-performance.md) for the tested
T4 scope; retest new hardware/workloads before claiming another gain.

## Established Python CUDA path

The remaining responsibilities, transfer design and recorded T4 measurements
below refer to `--engine python`, unless a section explicitly says otherwise.
They must not be relabeled as native C++ CPU/CUDA comparisons.

## Hardware scope of the reported benchmarks

The supplied Kaggle `nvidia-smi` output lists two Tesla T4 GPUs, each with
15,360 MiB, driver 580.178.04 and CUDA driver support 13.0. The backend uses the
process's current CUDA device, without multi-GPU sharding or cross-device updates.
The recorded notebook process was on GPU 0, while GPU 1 was idle. Reported timings
therefore describe single-T4 execution on a dual-T4 Kaggle host. The notebook's
memory sampler queried GPU 0 only; its values are not combined two-GPU usage.

## GPU and CPU responsibilities

| Learner | GPU training work | Work remaining on CPU |
| --- | --- | --- |
| PPO / masked PPO | Minibatch forward, clipped objective, entropy/value derivatives, backward, norm clipping, Adam and KL rejection | GAE/advantage normalization, private shuffle schedules, rollout collection |
| DQN / DDQN | TD targets, Huber loss, backward, reduction, clipping, Adam and scheduled target synchronization | Private replay/RNG sampling and publication of portable CPU snapshots; optional CPU optimizer comparison |
| A2C / REINFORCE / GRPO / MAPPO / TRPO / discrete SAC / QR-DQN | No training-update kernel yet; optional dense action evaluation | Existing learners and optimizers; GRPO trial worlds/evaluation |
| Recurrent PPO / LSTM PPO / legacy `q_network` | None | Entire learner |

`--cuda-inference auto` uses the existing CPU action-evaluation path for CUDA-trained
PPO, masked PPO, DQN and DDQN. It uses CUDA dense evaluation for the other supported
dense policies. This avoids launching small GPU inference calls every world step
when the useful GPU work is a training minibatch. `--cuda-inference cpu` forces CPU
actions; `--cuda-inference cuda` forces the supported CUDA action path and allows
comparison with the original prototype. Unsupported/custom controllers stay on CPU.
An entirely unsupported population rejects CUDA selection.

In the Python dispatcher, V7 late consequence adapters execute on CPU for every
learner. They
are excluded from CUDA training and inference qualification so accelerated paths
cannot silently bypass the learned adjustment. A mixed eligible population can
keep such animals on CPU; an all-late population has no eligible CUDA jobs and
rejects explicit CUDA selection. The fresh V7 default is late routing, so select
the supported input route explicitly when comparing CUDA kernels.

World physics, observations, reproduction, champion selection, recording and the
viewer keep their existing paths and formats. Learning schedules and batch sizes
are unchanged. Brains are never pooled into a shared species model.

## Training state and transfer boundaries

Ready ordinary/masked PPO updates are grouped by architecture, minibatch capacity
and objective/optimizer settings. Every animal retains its own epoch count,
shuffle RNG, samples, optimizer-step counter, KL stopping and metrics. Short final
batches and animals finishing early use inactive sample slots, not extra evidence.

For one group, parameters and private Adam moments/variances upload once. They
remain on-device across that group's epochs and minibatches. Each round transfers
only its observations, sample metadata, masks and small metric/acceptance summaries.
Updated parameters and optimizer buffers copy back once before champion selection,
child inheritance, diagnostics or checkpointing. Device state is not authoritative
across world steps: published CPU state remains the portable source of truth.
DQN/DDQN use the [resident optimizer path](#dqn-state-residency-and-publication) by default.
`--cuda-optimizer cpu` retains the gradient-download/CPU-Adam comparison path.

The new kernel stores activations and layer deltas per sample, then reduces their
products across the batch. It removes the former `animals × samples × parameters`
gradient tensor. Warps cooperate on each forward dot product, reading adjacent
weights. Reduction order can change floating-point rounding even in FP64.

Each workspace caches the exact uploaded FP32 weight bytes, including DQN targets.
Unchanged contents skip upload and native validation. Content comparisons detect
in-place writes and raw buffer edits; there is no reliance on a step counter alone.
Python staging arrays are reused, while model validity checks run in native code
on changed uploads. Group order/population changes still trigger uploads when bytes
differ. Cache/buffer ownership is per experiment; LRU eviction releases both staging
and device buffers. No cache is serialized.

## Where the CUDA path saves work

![Before and after DQN and DDQN data flow, showing reused staging, content-based uploads and compact gradient reduction](assets/diagrams/cuda-dqn-dataflow.svg)

The improvement comes from changing work and transfers along the learning path:

| Boundary | Original work | Revised work and architectural benefit |
| --- | --- | --- |
| Action selection | Small GPU inference calls every world step | Auto mode keeps DQN/PPO actions on native CPU, avoiding those GPU launches/transfers |
| Host preparation | Rebuild staging arrays and scan each weight in Python | Reuse fixed buffers; bulk copies and native validation reduce Python work |
| Weight transfer | Upload online and target weights for each training batch | Exact-content caches upload changed buffers; unchanged targets/weights stay on GPU |
| Dense forward | Each output thread walks a weight row serially | Warp lanes cooperate on a dot product and read adjacent weight elements |
| Gradient storage | Materialize every sample's full parameter gradient, then reduce | Keep activations/deltas and reduce their products directly, avoiding the large gradient tensor |
| DQN optimizer | Download gradients, widen FP32 values through Python, then run CPU clipping/Adam | Keep reduced gradients on GPU; clip, update private Adam state and synchronize targets there, then bulk-publish CPU snapshots |

For `M` independent brains, `B` samples, `P` parameters and `A` total activations,
the removed gradient tensor scales as `M × B × P`. The revised training scratch
scales with `M × B × A`, plus one `M × P` reduced gradient. Fewer large intermediate
writes/reads and allocations reduce memory traffic; the separate
[buffer-accounting table](#analytical-device-buffer-footprint) quantifies allocations.

Caches compare actual buffer contents, not only an update counter, so raw in-place
weight edits are observed. Changing group membership/order can require uploads.
The diagrams describe implemented mechanisms, not a measured time allocation to
each optimization; component profiling is required for that attribution.

## DQN state residency and publication

`--cuda-optimizer cuda` is the default **when the CUDA backend is selected**;
ordinary CPU training remains unchanged. One grouped update owns separate online,
target, first-moment and second-moment slots for every animal. The CPU samples
private replay buffers using the same RNG and training cadence, without allocating
an unused CPU gradient tree. Groups include architecture, sample count, algorithm,
discount, Huber threshold, clipping limit and learning rate. Update counters and
target synchronization decisions remain per animal.

The GPU computes TD targets, gradients, clipping and Adam. Optimizer arithmetic
widens gradients to double even with FP32 forward/backward, preserving the previous
CPU optimizer's arithmetic/storage contract: moments, variances and weights round
to FP32 on storage. FP32 forward/backward remains an explicit numerical tradeoff;
CUDA math is not promised to be bit-identical to CPU or earlier CUDA revisions.

Before the grouped call returns, coherent FP32 weights/moments/variances and small
loss summaries download and publish to the existing CPU-owned brain objects.
Targets update on the GPU and the matching CPU snapshot at each animal's configured
interval. Selection, offspring, diagnostics, serialization and checkpoints need no
new device-aware readers. Gradients never download on this path.

Exact-content caches retain device weights, targets and optimizer state across calls
only while their bounded workspace survives. CPU edits, model replacement, changed
slot order and population changes cause changed buffers to upload again. Failed
native updates invalidate all four upload caches. Eviction releases device buffers,
host mirrors and staging together; restore starts with cold caches on CPU. This is
bounded device residency with eager CPU publication, not GPU-only checkpoint state.

`--cuda-optimizer cpu` retains the earlier gradient-download path. When the rebuilt
CPU extension exposes `widen_f32`, one native loop exactly widens the complete FP32
gradient/loss array into a reusable FP64 buffer. Layer unpacking then uses same-type
bulk copies. Without that optional helper, the earlier conversion remains supported.
PPO and other learners ignore the DQN optimizer-placement option.

### Host unpacking measurement

On local macOS ARM64 / CPython 3.12, 64 private networks with layout
`[20,64,64,32,10]` contain 7,914 parameters each. A warmed microbenchmark of gradient
conversion plus layer unpacking (nine samples, five calls per sample, median per
call) measured **15.295 ms before versus 0.455 ms after: 33.6× faster**. Gradient
bytes matched exactly. The isolated whole-array conversion measured 15.964 ms versus
0.061 ms. These are host-only measurements, excluding GPU transfers, Adam and world
work; they do not establish a new full-loop CUDA speedup.

The earlier T4 FP32 DQN profile measured GPU computation at 0.134 s but CPU
optimizer/unpacking at 7.972 s; DDQN measured 0.190 s versus 8.494 s. That motivates
this revision. User-supplied V3 performance results are summarized below; numerical
hardware-regression output remains unverified here.

### Measured optimizer-placement tradeoff

User-supplied Kaggle T4 results, 1,000 steps, `[64,64,32]` hidden layers, matched
seeds 100–102, 32 MiB workspace and automatic CPU inference: FP64 GPU Adam was
1.051× faster for DQN and 1.118× for DDQN than V3's CPU-Adam path. In FP32 it was
slower (0.948×/0.963×). The fastest tested choice was `--cuda-precision fp32
--cuda-optimizer cpu`, with median loops of 8.637/9.173 seconds and paired overall
CPU-to-CUDA speedups of 1.745×/2.167×. FP64 plus GPU Adam remains the faster tested
choice within FP64. Defaults are unchanged; choose placement explicitly when tuning.
See the [V3 release comparison](releases/0.0.2.30.md#kaggle-t4-optimizer-comparison)
for host RAM, numerical/workload limits and the distinction from old-V2 comparisons.

### Best tested runtime settings

For dense DQN/DDQN on the measured Kaggle T4 workload, use these as starting
points rather than universal optimal settings:

| Goal | CUDA arithmetic | DQN/DDQN optimizer | Other tested execution settings |
| --- | --- | --- | --- |
| Fastest measured training loop | `fp32` | `cpu` | `--cuda-inference auto --cuda-batch-agents 64 --cuda-workspace-mb 32` |
| Retain FP64 arithmetic | `fp64` | `cuda` | Same inference, batch cap and workspace cap |

For a compatible dense DQN/DDQN environment, append:

```sh
--device cuda --cuda-precision fp32 --cuda-optimizer cpu \
  --cuda-inference auto --cuda-batch-agents 64 --cuda-workspace-mb 32
```

These are execution choices, not better learned weights or ecological calibration.
Scope: V3 source, one T4 per process, `[64,64,32]` hidden layers and the tested
population/update schedule. FP32 can alter learning numerics. The 32 MiB workspace
is a measured configuration, not proof that smaller/larger caps cannot improve
another workload. Other algorithms, larger brains and parallel jobs need separate
measurements. Keep CPU on unsupported hardware; no default/preset changes or
additional runtime experiments are implied by this recommendation. The detailed
benchmark evidence remains in the linked release and [performance guide](performance.md#dqn-gradient-publication-and-optimizer-placement).

## PPO state residency and publication

![Private PPO weights and Adam state stay on GPU across grouped minibatches; small reports return to the CPU scheduler before final state publication](assets/diagrams/cuda-ppo-residency.svg)

The original PPO CUDA path offloaded action evaluation while training stayed on
CPU. The revised path uploads each ready animal's weights and Adam state once,
then performs forward, loss, backward, clipping and Adam on GPU for its minibatches.
Only sample data and small metric/acceptance reports cross the boundary each round.
Weights and moments copy back once when the grouped update finishes.

Epochs, private shuffle RNGs, GAE and scheduling remain on CPU. A rejected animal
keeps its weights/moments and stops independently; the others continue. Published
CPU snapshots are coherent before champion selection, child inheritance,
diagnostics and checkpointing. GPU batching never merges animals' parameters or
changes their configured learning cadence. FP64 remains the default; optional
FP32 changes arithmetic, not this ownership structure.

## Build on Linux or Colab

Use an updated source checkout containing `tests/` and `work/`, Python 3.12–3.13
for the native CPU baseline, and an NVIDIA GPU/driver plus
[CUDA toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/).
Use the same GPU runtime for both CPU and CUDA benchmarks.

```sh
python -m pip install -e . setuptools wheel
python -m work.build_native
python -m wtf.native.cuda_build
WTF_TEST_CUDA=1 python -m unittest tests.test_cuda -v
```

**Rebuild from the updated source tree:** the Python dispatcher requires CUDA
ABI 3; new native C++ builds export supplemental dense ABI 2 in the same
`_cuda_dqn.so`. Native host CUDA API 2 also accepts dense ABI 1 for controlled
baselines; old hosts reject ABI 2. Libraries missing the selected path's required ABI reject
explicitly. NVCC/C++17 builds the
library without PyTorch, CuPy or NumPy. Imports never run a compiler. The default
architecture is `native`; use `--arch sm_75` for an explicit T4 target if necessary.
Portable wheels/sdists ship source, never device-local CUDA binaries.

For read-only installs, build with `--output /path/to/_cuda_dqn.so` and set
`WTF_CUDA_LIBRARY=/path/to/_cuda_dqn.so`. The published PyPI wheel may predate this
branch; use the matching checkout for these features.

## Arithmetic and inference controls

| Option | Meaning |
| --- | --- |
| `--device cpu` | Default CPU execution |
| `--device cuda` | Explicit experimental CUDA execution |
| `--cuda-precision fp64` | Default GPU arithmetic; FP32 stored parameters/Adam state |
| `--cuda-precision fp32` | Optional GPU arithmetic, activations and gradient buffers use FP32 |
| `--cuda-inference auto\|cpu\|cuda` | Choose CPU/native or CUDA action evaluation as described above |
| `--cuda-batch-agents N` | Maximum independent jobs grouped together; default 64, range 1–4096 |
| `--cuda-workspace-mb N` | Device workspace LRU budget in MiB; default 256, range 1–16384 |
| `--cuda-optimizer cpu/cuda` | DQN/DDQN optimizer placement; default cuda, cpu retains gradient download plus CPU Adam |
| `--cuda-profile` | Opt-in CUDA event and host packing/optimizer timings |

```sh
python -m wtf run ppo --runs 5 --seed 100 --progress --device cuda
python -m wtf run maskable_ppo --runs 5 --seed 100 --progress \
  --device cuda --cuda-precision fp32
```

FP32 affects GPU brain calculations only. It does not change world physics,
configuration values, replay dtypes, checkpoint formats or the default CPU path.
It can change actions, KL decisions, learned weights and subsequent trajectories;
reduced precision is a numerical tradeoff, not exact behavioral equivalence.
FP64 GPU sums and math also need not match CPU bit-for-bit.

The historical `dqn` preset uses legacy `q_network`, not dense DQN. The benchmark
constructs actual dense `dqn`/`ddqn` from the QR-DQN preset with its quantile option
removed. For custom JSON, see [policy definitions](additional-policies.md).

The device budget excludes driver/context and host memory. Host staging arrays and
exact-byte upload caches are bounded by live workspaces but consume additional RAM;
PPO rollouts and DQN replay also remain on the host. Profiled workspaces add two CUDA
events each. One model/minibatch exceeding the budget fails explicitly. Dense
layouts support 1–16 layers of widths 1–4096 and sample batches up to 4096.

Python callers use `experiment.set_training_device('cuda', precision='fp32',
inference='auto', optimizer='cuda', profile=False)`. Selecting CPU closes that experiment's cache.
Restore defaults to CPU; select CUDA and precision again after restoring. Backend
handles, profiling counters and execution choices are not checkpoint fields.
Evaluation remains CPU-only. Device errors abort visibly; resume a completed
checkpoint rather than retrying a partially advanced world as a transaction.

## Colab comparison

For this established Python-path comparison, use an updated source checkout and
rebuild the CPU extension and CUDA library before testing. Python CUDA ABI 3
rejects older shared libraries explicitly. Native C++ comparison uses the
separate benchmark and supplemental dense ABI described above. Run the
hardware suite first. For the first timing pass, compare CPU and optimized FP64:

```sh
python -m work.benchmark_cuda --algorithms ppo dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 32 --hidden 64 64 32 --seed 100 --repeats 1 \
  --cuda-precision fp64 --output .cache/cuda-fp64.json
```

Then benchmark optional FP32 separately:

```sh
python -m work.benchmark_cuda --algorithms ppo dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 32 --hidden 64 64 32 --seed 100 --repeats 1 \
  --cuda-precision fp32 --output .cache/cuda-fp32.json
```

The harness explicitly removes `late_consequence` and pins V7 templates to
`consequence_integration: input` in both CPU and CUDA arms. This preserves the
GPU-supported benchmark contract despite the newer fresh late default; it is not
a benchmark of late-adapter acceleration.

Each command runs six experiments sequentially: CPU/GPU for each learner. Both
species use the named learner; legacy controllers in mixed presets are replaced
with the named learner. Each subprocess receives the same fixed seed/configuration
within its pair. No recordings or checkpoints are written. Use `--repeats 3` for
multiple matched seeds after the first successful pass. Omit `--algorithms` to
exercise all eleven supported dense families; only PPO/masked PPO and DQN/DDQN have
training kernels. Use `--cuda-inference cuda` to isolate the forced-GPU action path.

Reports include complete loop/startup/warmup/steady time, actual seeds, step/update
counts, process peak RSS, native CPU backend, CUDA precision/inference strategy,
workspace bytes and kernel-job counts. Linux peak host RAM uses post-exec VmHWM
from `/proc/self/status` when available, avoiding inherited rusage peaks from a
large notebook parent. Timings include world work and transfers.
A speedup ratio is suppressed for unmatched counts, zero training updates, no CUDA
jobs, or a profiled run. Matching counts do not prove identical trajectories.

### Compare DQN optimizer placement

Use the same checkout to isolate placement from other code changes. The CPU
optimizer comparison already includes the new exact widening helper. Run each
precision separately, with profiling disabled for headline timings:

```sh
python -m work.benchmark_cuda --algorithms dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 32 --hidden 64 64 32 --seed 100 --repeats 3 \
  --cuda-precision fp64 --cuda-optimizer cpu --output .cache/dqn-host-adam.json
python -m work.benchmark_cuda --algorithms dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 32 --hidden 64 64 32 --seed 100 --repeats 3 \
  --cuda-precision fp64 --cuda-optimizer cuda --output .cache/dqn-device-adam.json
```

Repeat with `--cuda-precision fp32`, then use `--cuda-profile` in separate diagnostic
runs to distinguish host publication from GPU computation. Compare actual per-seed
steps/updates as well as timing and RAM. More state is resident on the GPU, and
publishing full optimizer snapshots can increase transfer volume; speed is to be
measured rather than inferred from fewer Python operations. Keep replay artifacts
and checkpoint contracts unchanged.

## Diagnose time and bytes

Run a separate diagnostic pass, not the headline timing comparison:

```sh
python -m work.benchmark_cuda --algorithms ppo dqn ddqn --devices cuda \
  --steps 1000 --warmup 32 --hidden 64 64 32 --seed 100 --repeats 1 \
  --cuda-precision fp32 --cuda-profile --output .cache/cuda-profile.json
```

The `accelerator` section reports:

- `packing_seconds`: host elapsed preparation/staging, including workspace allocation and PPO scheduling.
- `cpu_optimizer_seconds`: CPU gradient conversion/unpacking and Adam in comparison mode; CPU snapshot publication only in resident DQN mode. GPU Adam is included in `cuda_compute_seconds`.
- `dqn_optimizer`: selected DQN/DDQN optimizer placement, `cpu` or `cuda`.
- `cuda_upload_seconds`, `cuda_compute_seconds`, `cuda_download_seconds`: CUDA event
  elapsed intervals around each phase; upload intervals may include host cache
  checks/staging gaps between synchronous copies. They are not pure device busy time.
- `host_to_device_bytes`, `device_to_host_bytes`: actual requested copy bytes,
  including initial layout metadata; unchanged weights do not add transfer bytes.
- `weight_uploads`, `weight_cache_hits`: exact-content upload/cache decisions.
- `ppo_batches`, `ppo_model_updates`: grouped minibatch calls and completed private
  rollout updates; `records[].updates` is the actual optimizer-update count.

Event profiling introduces synchronization and overhead. Leave it off for speed
comparisons. Component counters do not account for every Python/CUDA runtime cost
and are not an additive replacement for full-loop timing. Process RSS is host memory;
workspace bytes exclude GPU context/driver overhead.

## Analytical device-buffer footprint

For 64 independent networks with layout `[20,64,64,32,10]` and 16 samples per
training batch, allocation formulas give the following DQN workspace sizes:

| Layout | Device buffer bytes | MiB | Reduction from original |
| --- | --- | --- | --- |
| Original FP64 gradient tensor | 77,449,792 | 73.862 | — |
| Revised FP64 activations/deltas | 11,569,728 | 11.034 | 85.06% |
| Revised optional FP32 | 7,814,976 | 7.453 | 89.91% |

These are exact buffer-accounting calculations, not measured peak GPU/RAM usage.
They exclude host staging/content caches, allocator overhead, CUDA context and
profiling events. They do not establish runtime improvements.

## Original prototype baseline

The user-reported single-pair Kaggle baseline used Python 3.13.16 and a Tesla T4
on a host with two T4 GPUs,
NVCC 13.0.88, seed 100, 1000 steps, hidden layers `[64,64,32]`, FP64 and forced CUDA
action evaluation. CPU native kernels were built in the same runtime.

| Learner | CPU loop | Original CUDA loop | Optimizer updates on each side |
| --- | --- | --- | --- |
| PPO | 32.721 s | 78.386 s | 14522 |
| DQN | 17.066 s | 35.288 s | 8144 |
| DDQN | 23.370 s | 38.820 s | 8714 |

Those numbers establish a slowdown for the original implementation and workload.
They are not results for the revised kernels. Later user-provided timing evidence
is recorded in [V2](releases/0.0.2.29.md#cuda-v1-to-v2-optimization-and-measured-result)
and [V3](releases/0.0.2.30.md#kaggle-t4-optimizer-comparison); numerical hardware
regressions and GPU-memory measurements are distinct validation requirements. Follow [NVIDIA's guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
on transfer reduction and coalesced access, and retain CPU whenever complete
training is faster there.
