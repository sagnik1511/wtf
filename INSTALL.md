# Install Wildlife Trial Framework

[Project overview](README.md) · [Python 3.12 rollout](docs/releases/0.0.1.31.md) · [Complete tutorial](docs/tutorial.md)

Choose a built Python wheel, a source checkout or Docker. Rollout **0.0.1.30**
adds package builds. TestPyPI trial uploads and production PyPI publication are
separate steps; see the [trial release procedure](docs/packaging.md#testpypi-trial-release). The distribution name is
`wtf-wildlife-trial-framework`, and the Python import is `wtf`.

For renamed imports and module locations, see [package layout and migration](docs/package-layout.md).

## Current source quick start

Current guides cover package 0.1.0.16 and the maintained source, including
V7/V8 sensing, fourteen neural learners plus GEP, optional native execution and
the current viewer. Use a source checkout for editable development. The distribution name is `wtf-wildlife-trial-framework`; import `wtf`.

```sh
git clone https://github.com/sagnik1511/wtf.git
cd wtf
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/wtf run ppo --runs 1 --steps 200 --seed 100 --progress
.venv/bin/wtf view --results results
```

The short run checks setup; 200 steps cannot establish reproduction or sustained
learning. Use configured horizons and multiple matched seeds for evaluation.
Python fallback needs no compiler; native kernels are optional. See
[the sensory tutorial](docs/tutorials/06-sensing-and-learning.md) for current
features and [compatibility](docs/compatibility.md) for artifact boundaries.

## Install from PyPI

Version [0.1.0.16](https://pypi.org/project/wtf-wildlife-trial-framework/0.1.0.16/)
is available as a portable wheel and source archive:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install wtf-wildlife-trial-framework==0.1.0.16
.venv/bin/wtf validate --all-presets
.venv/bin/wtf run ppo --runs 1 --steps 200 --seed 100 --progress
.venv/bin/wtf view --results results
```

The compiler-free wheel uses the Python engine; the native C++ engine and CUDA
library remain optional source builds. The older 0.0.2.9 instructions remain in
the [historical installation reference](docs/archive/published-installation.md);
they do not describe current reader/learner capabilities.

## Install the built wheel

Build and validate the current checkout, then install its wheel in a fresh env:

```sh
.venv/bin/python -m pip install build twine
.venv/bin/python -m build --outdir dist/current
.venv/bin/python -m twine check --strict dist/current/*
python3.12 -m venv /path/to/test-env
/path/to/test-env/bin/python -m pip install dist/current/*.whl
```

Build into a clean output directory. A local artifact's version label alone does
not establish equivalence to an older registry download; retain source provenance
and the artifact actually tested. Presets, maps and viewer assets are included.
See [package verification](docs/packaging.md) for isolated install checks.

## Local Python installation

The project declares Python 3.12+. Python 3.12 matches the Docker runtime and is
suitable for the optional native backend. A modern browser runs the viewer;
Node.js, npm, PyTorch, NumPy and a GPU are not runtime requirements.

On macOS or Linux:

```sh
cd /path/to/wtf
python3.12 -m venv .venv
.venv/bin/python -m pip install --cache-dir .cache/pip -r requirements.txt
.venv/bin/python -m wtf.cli --help
```

Keep subsequent Python packages inside `.venv`. The only current runtime
dependency is `tqdm`; a compiler is unnecessary for the Python fallback.

Run one short experiment, then start the offline viewer:

```sh
.venv/bin/python -m wtf.cli environments/maskable_ppo.json \
  --runs 1 --steps 200 --seed 100 --progress
./run.sh
```

Open <http://127.0.0.1:8000>, choose the saved experiment and click
**Load recording**, then **Play recording**. Training and playback are separate
processes. The 200-step run is an installation check; increase the duration for
behavior evaluation and reproduction maturity. Press Ctrl+C to stop the viewer.
If port 8000 is occupied, use `./run.sh --port 8001`.

The launcher can create `.venv` but does not install `requirements.txt` for you.
You can also start playback directly:

```sh
.venv/bin/python -m wtf.server --results results --port 8000
```

On Windows PowerShell, use the same CLI with the virtual environment executable:

```powershell
cd C:\path\to\wtf
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m wtf.cli environments/maskable_ppo.json --runs 1 --steps 200 --seed 100 --progress
.\.venv\Scripts\python.exe -m wtf.server --results results --port 8000
```

Use the Python fallback where a native build is unavailable; the shell launchers
are optional on Windows.

## Optional native CPU kernels

On a supported CPython/compiler setup, install the build dependency into `.venv`
and build from the checkout root:

```sh
.venv/bin/python -m pip install setuptools
.venv/bin/python -m work.build_native
.venv/bin/python -c "from wtf.native.kernels import status; print(status())"
```

Current native dispatch supports CPython 3.12–3.13. Other supported Python
runtimes use the reference path. Imports do not invoke a compiler. Native files
are specific to Python, OS and architecture; rebuild rather than copying them
between machines. See [native kernels](docs/native-kernels.md) for compiler
requirements, exactness constraints and explicit fallback selection.

## Docker installation

Install Docker with its Compose plugin, then from the checkout:

```sh
sh docker/wtf.sh build
sh docker/wtf.sh train environments/maskable_ppo.json --runs 1 --steps 200 --seed 100 --progress
sh docker/wtf.sh view
```

Open <http://127.0.0.1:8000>. The launcher maps the host user and stores results
under the checkout's `results/`; the viewer mounts them read-only. Training is
not started automatically by the viewer service. Use `sh docker/wtf.sh view 8001`
for another port, and `sh docker/wtf.sh down` to remove Compose containers/network
without deleting results. With `WTF_BUILD_NATIVE=0`, the build skips compiler
installation and uses the Python backend. Details, direct Compose commands and
custom configurations are in the [Docker guide](docs/docker.md).

Docker files are supplied for this rollout, but images/containers were not built
or run during its preparation. Validate the build, networking and mounted output
on your Docker host before relying on that deployment path.

## Files and next steps

Runtime outputs belong in ignored `results/`, outside the source/configuration
files. Keep a complete experiment directory when transferring it, including
referenced champion model/config pools. Installing an updated source checkout
does not convert saved artifacts; consult the [compatibility policy](docs/compatibility.md).

- [Complete Markdown tutorial](docs/tutorial.md): configuration, all example code,
  recording, analysis and checkpoint restoration.
- [Run and resume guide](docs/running.md): full CLI, seeds and multi-run handling.
- [Viewer appearance](docs/viewer-visual-reference.md): objects, themes, sight,
  brain diagnostics and optional simulated day/night.
- [Customization handbook](docs/customization.md): all setup controls, complete
  field/command definitions and species/policy extension workflows.
- [Development setup](docs/development.md): formatters and tests; these are not
  needed just to run the simulator or viewer.


## Optional native episode engine

The [C++ CPU engine](docs/native-engine.md) is separate from the C numerical
kernels. It needs a C++17 compiler, Python development headers, zlib and liblzma
when built. On Ubuntu/Debian install `build-essential python3-dev zlib1g-dev
liblzma-dev`; on macOS install Xcode Command Line Tools and `brew install xz`.
Nonstandard library prefixes can be supplied through `WTF_ZLIB_ROOT` and
`WTF_LZMA_ROOT`. Native wheels also need these runtime libraries resolved on their
target platform; portable Python wheels do not add these build dependencies.
From a checkout, run `.venv/bin/python -m work.build_native_engine`; select it
with `wtf run ppo --engine cpp`. To build a native wheel, set
`WTF_BUILD_ENGINE=1` when running `python -m build --wheel`. Set
`WTF_BUILD_NATIVE=1` too if that wheel should also contain the existing C kernels.
Portable wheels keep the Python reference engine; imports never compile code.
The native engine covers all 14 built-in CPU learners and current world/sensory
features, including native episode initialization/chaining. Python remains the
default and is required for Python execution overrides and exact legacy
FP64-stored controller continuation. Optional [native CUDA training](docs/cuda.md#native-c-session-with-optional-cuda-math)
keeps execution in C++ while selected dense minibatch math runs on Linux/NVIDIA;
build both the C++ engine and CUDA library from that checkout. Current pinned
staging uses native host CUDA API 2 plus dense ABI 2; the new host also accepts
legacy dense ABI 1 for baseline/rollback, while old hosts reject ABI 2. Building
a separate library with `--output` requires selecting it through
`WTF_CUDA_LIBRARY`; see [the controlled comparison](docs/cuda.md#compare-staging-libraries-on-kaggle).
CPU-only native builds do not need a CUDA compiler. [Scoped T4 device validation and performance](docs/native-cuda-performance.md)
are available for the pre-staging ABI-1 baseline; current staging needs new
NVIDIA validation, and exact long-run CPU/GPU continuation is not established. Rebuild
and validate for each interpreter/platform;
a compiler is not required to read the resulting saved recordings.
