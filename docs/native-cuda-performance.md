# Native CUDA performance and tuning

[CUDA setup and ownership](cuda.md) · [Performance](performance.md) · [Experimentation decisions](experimentation.md)

The native C++ CUDA integration has measured speed gains on a single Tesla T4. The strongest current optimization target is learner work outside the dense backend, together with dense forward execution. Larger cache budgets and larger thread blocks did not establish a better default in the measured workload.

All recorded tables on this page measure the **pre-staging dense-ABI-1 implementation at `7d41666`**. The newer [contiguous-output/pinned-staging source](cuda.md#contiguous-outputs-and-pinned-staging) uses dense ABI 2 and has no NVIDIA before/after measurements yet; do not relabel these timings or memory peaks as its results.

These are scoped implementation benchmarks, not evidence of better animal behavior or an unrestricted GPU-support guarantee. CPU remains the default; FP64 remains the default CUDA precision.

## Measurement scope

| Item | Captured scope |
| --- | --- |
| Source | Commit `7d41666`, `late-consequence-cuda` branch; collected 2026-12-03 |
| Host | Kaggle Linux x86-64, CPython 3.13.16 |
| GPU | Tesla T4, 15,360 MiB; two installed, one GPU used per worker |
| Toolchain | Driver 580.178.04, CUDA driver support 13.0, NVCC 13.0.88; Nsight Systems 2025.3.1.0 |
| Execution | Full C++ CPU versus C++ CPU owner with optional CUDA physical-network forward/backward |
| Workload | Workflow requested 1,000 total steps, 128 warm-up steps, then 872 timed steps; baseline hidden widths `[64, 64, 32]` |
| Learning | Private per-animal controllers, replay/rollouts, optimizer and RNG; CPU action inference, objectives, late heads, targets, clipping and Adam |
| Capture | No replay/checkpoint/champion IO in loop timings; checkpoint digests are computed afterward in memory |
| Repetition | Main comparisons: seeds 100, 101, 102, one measurement per seed/arm; shape/cache and profiling checks use seed 100 |

The supplied terminal transcript records build identity, hardware, work counts and results, but not every resolved configuration or command. Workload shapes/modes refer to the accompanying benchmark workflow; the FP32 three-seed pass was explicitly confirmed by the experiment owner. Keep the raw transcript and structured extraction local. Reproductions should additionally retain exact commands, precision, resolved configurations and clock/power conditions.

## Timing and correctness scope

At the pre-staging baseline, the real-device `NativeCudaHardwareTests` gate passed: one test method covers four learners with late routing both off and on, using a 40-step fixture with four founders, hidden widths `[7, 5]` and minibatches of four. It requires real GPU work, compares the short-run world exactly, checks brain state recursively with `rtol=2e-5`, `atol=1e-6`, and matches update counts. This is FP64 device validation, not an FP32 numerical-equivalence test.

All 36 longer CPU/CUDA checkpoint comparisons in the three-seed timing passes reported **nonidentical full checkpoint hashes**, including FP64. Matching steps/updates is necessary work-accounting evidence, not proof of identical weights or trajectories. A hash mismatch does not identify whether a world field, brain value, optimizer state or another field differs; do not infer either equal or different ecological outcomes without a fieldwise comparison.

The launch/cache variants are a separate control: all 16 nondefault GPU cases matched their four default-GPU references exactly. The 20 reported hash checks include four baseline self-comparisons. That does not make those GPU checkpoints equal to CPU checkpoints. Default CPU simulation and existing artifact/viewer contracts are not redefined by this benchmark.

## Matched multi-seed throughput

Speedup is `CPU loop seconds / CUDA loop seconds`, calculated for each matched seed and then summarized by its median. A value above one favors CUDA. Warm-up, initialization and artifact IO are excluded. Ratios are not confidence intervals or ratios of independently pooled medians.

| Learner | FP64, late off | FP64, late on | FP32, late on |
| --- | ---: | ---: | ---: |
| PPO | 1.270× | 1.202× | 1.456× |
| Masked PPO | 1.265× | 1.221× | 1.432× |
| DQN | 1.154× | 1.159× | 1.337× |
| DDQN | 1.098× | 1.090× | 1.217× |

Each entry summarizes three matched seed pairs with positive CUDA work. FP32 changes GPU arithmetic and can change learning. These numbers support an optional performance choice, not an exact continuation substitute. Late-off/on also changes the input route and resulting workload; its timing difference is not an isolated measurement of adapter cost.

## Model size, cache and precision checks

The final preflight-enabled sweep below contains one seed-100 CPU/CUDA pair per case. A preceding sweep of the same labels showed similar direction; do not count those repeated seed-100 passes as independent world seeds. Values below are the final sweep, not selected maxima.

| Declared case | PPO | Masked PPO | DQN | DDQN |
| --- | ---: | ---: | ---: | ---: |
| Baseline, FP64 and late on | 1.202× | 1.197× | 1.108× | 1.069× |
| Wider `[256, 256, 128]` | 1.509× | 1.521× | 1.406× | 1.302× |
| Four hidden layers `[64, 64, 64, 32]` | 1.236× | 1.236× | 1.161× | 1.110× |
| 16 MiB workspace | 1.215× | 1.180× | 1.121× | 1.054× |
| Early consequence input route | 1.262× | 1.235× | 1.117× | 1.088× |
| FP32, late on | 1.436× | 1.403× | 1.310× | 1.192× |

Wider models increased the CPU/CUDA speedup in these pairs. This does not mean they completed sooner or learned better: architecture changes can alter behavior and work. The small-cache test did not show a repeatable performance advantage. No default changes follow from one seed.

The schema supports one to four hidden layers. A five-layer notebook case was invalid and corrected; it was not a CUDA execution failure. Preflight should use the same `work.benchmark_cpp_cuda.settings` builder on every planned learner/seed/shape before starting long jobs, while separately validating precision and workspace controls. The supplied final notebook reported 24/24 valid cases. This notebook preflight is not a new maintained CLI flag.

## Process memory and instrumentation overhead

In the three-seed FP64 late-on comparisons, observed CPU host peaks ranged from 43.6 to 54.5 MiB and CUDA-worker host peaks from 147.3 to 157.4 MiB. The measured throughput improvement did not reduce process RAM.

NVML sampled the worker PID every 20 ms across startup, warm-up and execution. The unprofiled CUDA workers peaked at 106 MiB for PPO/masked PPO and 104 MiB for DQN/DDQN. These are driver-accounted sampled process peaks, not guaranteed all-instant maxima. Whole-device peaks of 555.2–557.2 MiB include other processes/context allocations and must not be attributed entirely to the worker.

Nsight-instrumented workers showed 697.6–711.7 MiB host peaks and 132–134 MiB sampled process VRAM. Those are profiling costs, not ordinary runtime memory claims. Backend `peak_workspace_bytes` tracks host/device buffers and excludes driver/context memory; it is a different measurement from NVML process VRAM.

## Where the measured time goes

The following native phase breakdown is a separate diagnostic pass: FP64, late on, seed 100, 872 timed steps. `learn` includes the dense-backend wall interval. The final column is `learn − dense wall`; it includes remaining learner work, not an isolated Adam, target or late-head timer.

| Learner | Profiled loop (s) | Learn (s) | Dense backend wall (s) | Learner outside backend (s) |
| --- | ---: | ---: | ---: | ---: |
| PPO | 6.4758 | 4.9573 | 2.1490 | 2.8083 |
| Masked PPO | 9.6832 | 7.2916 | 3.1349 | 4.1567 |
| DQN | 7.7770 | 6.6336 | 2.1591 | 4.4745 |
| DDQN | 10.7971 | 9.6013 | 2.2314 | 7.3699 |

Learning accounts for about 75–89% of these CUDA loops. Learner work outside the dense backend alone accounts for about 43–68% of the loop. Effective backward minibatches were only 15.7–16.0 samples from one animal. Physics plus observations was a much smaller share here; that is not a claim about larger populations or more complex maps.

Collect this existing low-level phase report through the Python wrapper:

```python
from work.benchmark_cpp_cuda import settings
from wtf.experiment.native import NativeExperiment

config = settings("ppo", 1000, 100, [64, 64, 32], "on")
experiment = NativeExperiment(config)
experiment.set_training_device("cuda", optimizer="cpu", inference="cpu")
experiment.run(128)
before = experiment.training_device_status()
report = experiment.run(872, options={"profile_native": True})
after = experiment.training_device_status()
print(report["profile_native"])
counters = ("forward_calls", "backward_calls", "upload_bytes", "download_bytes",
            "forward_wall_seconds", "backward_wall_seconds")
print({name: after[name] - before[name] for name in counters})
```

`profile_native` phases reset for each `run()` call. Accelerator counters are cumulative across the backend lifetime, including warm-up and native session replacement; use before/after differences for the timed window. Workspace gauges/peaks are absolute measurements, not additive counters.

Use `profile=False` for the backend in this phase diagnostic; `profile_native` times C++ phases. CUDA-event profiling and Nsight are separate diagnostic tools. Do not promote profiled loop ratios as headline speedups.

### Device work and blocking API time

These Nsight totals come from another after-warm-up diagnostic pass. Kernel and copy rows are summed device-operation durations; API rows are host call durations and can include waiting for preceding kernels. They overlap: **do not add them to each other or subtract them across different passes**. Nsight memory tables use decimal MB, while backend transfer counters and this guide's memory quantities use binary MiB.

| Learner | GPU kernels (s) | GPU H2D + D2H copies (s) | Host `cudaMemcpy*` calls (s) | Kernel launches |
| --- | ---: | ---: | ---: | ---: |
| PPO | 1.6020 | 0.0927 | 1.8196 | 51,191 |
| Masked PPO | 2.3165 | 0.1352 | 2.6326 | 76,564 |
| DQN | 1.6191 | 0.0762 | 1.8172 | 49,940 |
| DDQN | 1.6705 | 0.0786 | 1.8833 | 51,524 |

Dense forward kernels account for 76–78% of recorded kernel time. Actual device copy durations are small relative to kernels, while blocking copy APIs consume much longer host intervals. This is evidence of synchronization/waiting as well as copy overhead, not proof that PCIe bandwidth is the main bottleneck. Thousands of private updates launch roughly eleven kernels each; batching/fusion remains a hypothesis to benchmark. CUDA allocation API time was below 1.2 ms in the instrumented PPO-family traces, and no workspace evictions occurred.

## Workspace and thread-block decisions

A workspace budget limits tracked host plus device cache buffers. It does not reserve that much VRAM or set a GPU-core quota. Native dense launches currently use 128 threads per block; the runtime chooses a grid from the work size. The 64-entry workspace cap is also not a core limit. `--cuda-batch-agents` belongs to the separate Python dispatcher and does not enable native inter-animal batching.

Temporary source copies tested 128/256/512 threads per block and 256/512/1,024 MiB budgets, one knob at a time. No committed kernel or preset was changed. All 16 nondefault variants matched their four default-GPU references. The following ratios compare default GPU time with the variant; values below one are slower:

| Learner | 256 threads, 256 MiB | 512 threads, 256 MiB | Peak default workspace (MiB) | Cached workspaces / evictions |
| --- | ---: | ---: | ---: | ---: |
| PPO | 1.003× | 0.900× | 9.0 | 20 / 0 |
| Masked PPO | 1.007× | 0.895× | 10.7 | 23 / 0 |
| DQN | 0.859× | 0.795× | 0.4 | 1 / 0 |
| DDQN | 0.903× | 0.731× | 0.4 | 1 / 0 |

Raising the budget to 512/1,024 MiB produced default/variant ratios from 0.983× to 1.006×, with zero evictions and peaks far below the 256 MiB allowance. That establishes no useful larger-cache win. The 256-thread PPO-family gains were only 0.3–0.7%, while DQN/DDQN became slower; 512 threads slowed every learner. These are one-seed exploratory timings, not significance tests. **Retain the 128-thread launch and 256 MiB default budget.**

## Current optimization priorities

Current source implements contiguous outputs and bounded reusable pinned staging as a response to the blocking-copy profile. The operation still synchronizes; this is not GPU residency, an asynchronous pipeline or a measured speedup. Extra device outputs and pinned host payloads consume memory. Use the [isolated ABI-1/ABI-2 comparison](cuda.md#compare-staging-libraries-on-kaggle) before adopting performance claims. All remaining candidates below still require their own evidence.

| Priority | Measured reason | Decision boundary |
| --- | --- | --- |
| Attribute CPU learner remainder | 43–68% of CUDA loop lies in learning outside the dense backend | Add finer measurements for targets/replay, loss/late processing, clipping and Adam before blaming one component. |
| Improve dense forward math | Forward kernels consume 76–78% of kernel time | Prototype tiled/batched matrix work; different reductions require numerical and behavior checks. |
| Reduce per-model dispatch and intermediate publication | About 50k–77k kernel launches per diagnostic; blocking API intervals exceed device copy durations | Test independent-model batching, operation fusion or GPU residency while preserving private RNG/optimizer ownership, KL rejection and coherent exports. None is established by this transcript. |
| Keep memory bounded | Larger cache budgets showed no benefit and CUDA increased host RSS | Prefer staging/layout reuse over reserving more memory. |
| Measure production IO separately | All reported loop timings omit artifact IO | Replay/checkpoint cost and viewer latency remain separate validation targets. |

The transcript contains no completed population × minibatch-size sweep, no multi-GPU scaling result, and no frozen-policy learning-quality evaluation. There is therefore no measured animal-count/batch crossover to recommend yet. Larger populations may shift costs toward physics, observations and inference. Retest promising runtime settings on multiple seeds and repeated measurements before changing defaults.

## Reproduce the native comparison

Use the matching source checkout and rebuild both native engine and CUDA library on the NVIDIA host; see [setup and eligibility](cuda.md#build-and-run-the-native-gpu-path). Keep precision explicit and separate from workload changes.

```sh
for late_mode in off on; do
  python -m work.benchmark_cpp_cuda \
    --algorithms ppo maskable_ppo dqn ddqn --devices cpu cuda \
    --steps 1000 --warmup 128 --hidden 64 64 32 \
    --seeds 100 101 102 --repeats 1 \
    --late "$late_mode" --cuda-precision fp64
done

python -m work.benchmark_cpp_cuda \
  --algorithms ppo maskable_ppo dqn ddqn --devices cpu cuda \
  --steps 1000 --warmup 128 --hidden 64 64 32 \
  --seeds 100 101 102 --repeats 1 --late on --cuda-precision fp32
```

For a budget check, the benchmark helper accepts `--workspace-mb`; the run CLI uses `--cuda-workspace-mb`. Thread-block variants require a source rebuild and are not exposed as a runtime CLI flag. Capture real VRAM with NVML and use Nsight kernel/copy/API reports for device/host attribution. Never label `dense wall − kernel time` as pure transfer time.
