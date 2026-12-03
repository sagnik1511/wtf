"""Python queries and episode setup for the standalone C++ simulation loop.

World stepping, sensing, every built-in learner, lifecycle and episode setup
run natively. Python validates configuration and reads/writes existing artifacts.
Query copies never become the native session's live owners.
"""

from array import array
import copy
import importlib
import os
from pathlib import Path
import random
import secrets

from wtf.config import fresh_config, validate
from wtf.experiment.runner import Experiment
from wtf.learning.ppo import MLP, PPOBrain
from wtf.simulation.world import World
from wtf.learning.brains import model_signature
from wtf.native.numeric import precision_of


def _engine_module():
    """Load the optional extension only when native execution is requested."""
    try:
        engine = importlib.import_module("wtf.native._engine")
    except ImportError as error:
        raise RuntimeError(
            "The standalone C++ engine is unavailable. Build it with "
            "`.venv/bin/python -m work.build_native_engine` from the checkout, "
            "or install a source build with WTF_BUILD_ENGINE=1. "
            "Use a supported CPython interpreter."
        ) from error
    required = (
        "create",
        "bootstrap",
        "next_run",
        "run",
        "checkpoint",
        "observations",
        "snapshot",
    )
    if (
        any(not hasattr(engine, name) for name in required)
        or getattr(engine, "lifecycle_version", 0) < 17
    ):
        raise RuntimeError(
            "The installed standalone C++ engine is outdated; rebuild it with "
            "`.venv/bin/python -m work.build_native_engine`."
        )
    return engine


def _validate_mode(mode):
    """Reject unsupported execution modes before native initialization."""
    if mode not in ("train", "evaluate", "random"):
        raise ValueError("The C++ engine requires train, evaluate or random mode")


def _has_python_overrides(instance):
    """Detect instance replacements for built-in class methods before import."""
    return any(callable(getattr(type(instance), name, None)) for name in vars(instance))


def _require_native_owner(instance, expected, label):
    """Validate executable collaborators before importing their plain state."""
    # Exact built-in owners are required; native calls cannot dispatch subclasses.
    # pylint: disable=unidiomatic-typecheck
    if instance is not None and (
        type(instance) is not expected or _has_python_overrides(instance)
    ):
        raise ValueError(f"The C++ engine does not support Python {label} overrides")


def _validate_runtime_owners(experiment):
    """Check private world/bookkeeping/RNG owners once, outside the hot loop."""
    # The import boundary validates the collaborators whose state it transfers.
    # pylint: disable=protected-access
    # These optional execution imports belong to native selection, not root import.
    # pylint: disable=import-outside-toplevel
    from wtf.simulation import geography, social, tracking
    from wtf.learning import consequences
    from wtf.learning.gep import GEPMemory
    from wtf.experiment import early_stopping, lineage
    from wtf.storage import library

    world = experiment.world
    for owner, expected, label in (
        (world.geography, geography.Geography, "geography"),
        (world._social, social.SocialState, "social"),
        (
            getattr(world._social, "knowledge", None),
            consequences.Consequences,
            "consequence",
        ),
        (world._tracking, tracking.Tracking, "tracking"),
        (
            getattr(world._tracking, "visual", None),
            tracking.VisualMemory,
            "visual-memory",
        ),
        (getattr(world._tracking, "scent", None), tracking.ScentField, "scent"),
        (experiment.champions, library.ChampionBook, "champion"),
        (experiment.champions.lineage, lineage.LineageBook, "lineage"),
        (experiment.early_stopping, early_stopping.EarlyStopping, "early-stopping"),
        (world.rng, random.Random, "random-generator"),
        (experiment.seed_rng, random.Random, "random-generator"),
    ):
        _require_native_owner(owner, expected, label)
    for bank in getattr(experiment, "gep_knowledge", {}).values():
        _require_native_owner(bank, GEPMemory, "GEP-knowledge")
    for owner in experiment.brains.values():
        if owner.config["type"] == "gep":
            _require_native_owner(owner.memory, GEPMemory, "GEP-memory")
        for label in ("rng", "training_rng", "group_rng"):
            _require_native_owner(
                getattr(owner, label, None), random.Random, "random-generator"
            )


def _policy_head_networks(brain):
    """Validate optional executable heads and expose their standard networks."""
    # Head modules load only for native validation.
    # pylint: disable=import-outside-toplevel
    from wtf.learning.auxiliary_consequence import AuxiliaryConsequence
    from wtf.learning.late_consequence import LateConsequence

    networks = []
    for field, expected in (
        ("auxiliary", AuxiliaryConsequence),
        ("late", LateConsequence),
        ("target_late", LateConsequence),
        ("reference_late", LateConsequence),
    ):
        head = getattr(brain, field, None)
        _require_native_owner(head, expected, "head")
        if head is not None:
            networks.append(head.network)
    return networks


def _validate_gep_policy(brain):
    """Reject execution overrides without inventing a neural-network interface."""
    # Native ownership is selected explicitly; keep ordinary package imports lazy.
    # pylint: disable=import-outside-toplevel
    from wtf.learning.gep import GEPBrain

    # Exact classes intentionally prevent bypassing Python user hooks in C++.
    # pylint: disable=unidiomatic-typecheck
    if type(brain) is not GEPBrain or _has_python_overrides(brain):
        raise ValueError("The C++ engine does not support Python policy overrides")


def _validate_policy(brain):
    """Reject custom Python hooks instead of silently bypassing their behavior."""
    # Native imports are explicit and optional; ordinary Python runs stay lazy.
    # pylint: disable=import-outside-toplevel
    from wtf.learning.brain import Brain
    from wtf.learning.brains import advanced_brain
    from wtf.learning import policy_gradients
    from wtf.learning.contextual_ppo import LocalMLP, CentralNetwork
    from wtf.learning.policy_networks import PolicyBundle
    from wtf.learning.recurrent_ppo import GRUNetwork
    from wtf.learning.lstm_ppo import LSTMNetwork
    from wtf.learning.ppo import PhysicalMLP

    kind = brain.config["type"]
    if kind == "gep":
        _validate_gep_policy(brain)
        return
    expected = {
        "q_network": Brain,
        "ppo": PPOBrain,
        "a2c": policy_gradients.A2CBrain,
        "reinforce": policy_gradients.ReinforceBrain,
        "grpo": policy_gradients.GRPOBrain,
    }.get(kind)
    if expected is None:
        expected = advanced_brain(kind)
    # Exact classes are intentional: native calls cannot honor subclass overrides.
    # pylint: disable=unidiomatic-typecheck
    if type(brain) is not expected or _has_python_overrides(brain):
        raise ValueError("The C++ engine does not support Python policy overrides")
    pending = [
        getattr(brain, key, None)
        for key in ("network", "target_network", "reference_network")
    ]
    pending.extend(getattr(brain, "target_critics", ()))
    pending.extend(_policy_head_networks(brain))
    seen = set()
    while pending:
        network = pending.pop()
        if network is None or id(network) in seen:
            continue
        seen.add(id(network))
        if type(network) not in (
            MLP,
            PhysicalMLP,
            LocalMLP,
            CentralNetwork,
            PolicyBundle,
            GRUNetwork,
            LSTMNetwork,
        ) or _has_python_overrides(network):
            raise ValueError("The C++ engine does not support Python network overrides")
        pending.extend(
            getattr(network, key, None) for key in ("actor", "critic", "head")
        )
        pending.extend(getattr(network, "critics", ()))


def _validate_world_observation(observation, version=1):
    """Native world serialization requires the canonical integer heading pair."""
    offset = 7 if version == 6 else 2
    if len(observation) < offset + 2 or any(
        isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 0, 1)
        for value in observation[offset : offset + 2]
    ):
        raise ValueError(
            "The C++ engine requires canonical integer world headings; "
            "use the Python engine for custom observation samples"
        )


def _validate_existing_observations(experiment):
    """Check live and buffered world inputs before native ownership begins."""
    for animal_id, observation in experiment.observations.items():
        template = experiment.brains[animal_id].config
        if template["type"] == "gep" and "gep_scene" in template:
            # Direct scene vectors have no canonical heading pair at offsets 2/3.
            continue
        _validate_world_observation(
            observation,
            experiment.brains[animal_id].config.get("observation_version", 1),
        )
    for brain in experiment.brains.values():
        if brain.config["type"] == "gep":
            # GEP buffers compact return cases, not full observation tuples.
            continue
        version = brain.config.get("observation_version", 1)
        for field in ("rollout", "trajectory", "replay"):
            for sample in getattr(brain, field, ()):
                _validate_world_observation(sample.observation, version)
                following = getattr(sample, "next_observation", None)
                if following is not None:
                    _validate_world_observation(following, version)
        pending = getattr(brain, "pending", None)
        if pending is not None:
            _validate_world_observation(pending[0], version)


def _pack_import_models(state):
    """Pack only explicitly FP32 model arrays in this detached import payload.

    Parameters already underwent FP32 storage rounding in their owning brain.
    Observations, rewards, RNGs and FP64 legacy snapshots remain untouched.
    """
    packed = {}

    def parameters(value):
        cached = packed.get(id(value))
        if cached is not None:
            return cached[1]
        if isinstance(value, dict):
            # Keep shared parameter blocks shared across the boundary conversion.
            packed[id(value)] = (value, value)
            for key, item in value.items():
                value[key] = parameters(item)
        elif isinstance(value, list):
            if not value or not isinstance(value[0], (dict, list)):
                result = array("f", value)
                packed[id(value)] = (value, result)
                return result
            packed[id(value)] = (value, value)
            for index, item in enumerate(value):
                value[index] = parameters(item)
        return value

    # This explicit checkpoint-field allowlist also appears in lifecycle tests;
    # inferring parameter arrays could silently cast observations or metadata.
    # pylint: disable=duplicate-code
    fields = (
        "weights",
        "target",
        "network",
        "moments",
        "variances",
        "target_network",
        "reference_network",
        "target_critics",
    )
    for brain in state["brains"].values():
        if brain.get("precision") == "float32":
            for field in fields:
                if field in brain:
                    brain[field] = parameters(brain[field])
            for head in ("auxiliary", "late", "target_late", "reference_late"):
                if head in brain:
                    for field in ("network", "moments", "variances"):
                        brain[head][field] = parameters(brain[head][field])

    visited = set()

    def models(value):
        if not isinstance(value, dict) or id(value) in visited:
            return
        visited.add(id(value))
        if value.get("precision") == "float32" and "parameters" in value:
            for field in ("parameters", "auxiliary_parameters", "late_parameters"):
                if field in value:
                    value[field] = parameters(value[field])
        for child in value.values():
            if isinstance(child, dict):
                models(child)

    for field in (
        "champions",
        "initial_models",
        "run_initial_models",
        "initial_weights",
    ):
        models(state.get(field, {}))
    return state


# Explicit detached query and native IO methods form one session API.
# pylint: disable-next=too-many-public-methods
class NativeExperiment:
    """Own a native session while retaining detached, Pythonic query access.

    ``run`` makes one extension call and never restores Python world or brain
    objects. ``to_python``/``query`` and the ``world``/``brains`` properties create
    independent query copies; editing those copies does not edit this session.
    ``next_run`` performs champion chaining and world/controller initialization
    natively. Python restoration is reserved for explicit queries and legacy imports.
    """

    def __init__(
        self, config, mode="train", library_root=None, *, freeze_evaluation_brains=False
    ):
        # Validate controls here; current binaries resolve model files natively.
        # pylint: disable=import-outside-toplevel
        from wtf.storage.library import DEFAULT_LIBRARY, load_initial_models

        validated = fresh_config(config)
        _validate_mode(mode)
        if not isinstance(freeze_evaluation_brains, bool) or (
            freeze_evaluation_brains and mode != "evaluate"
        ):
            raise ValueError(
                "Frozen brains require evaluate mode and a boolean setting"
            )
        engine = _engine_module()
        metadata = {
            "config": validated,
            "mode": mode,
            "freeze_evaluation_brains": freeze_evaluation_brains,
        }
        if validated["experiment"]["world_seed_policy"] == "random":
            metadata["randomization_seed"] = secrets.randbits(64)
        self._engine = engine
        if hasattr(engine, "bootstrap_files"):
            self._handle = engine.bootstrap_files(
                metadata, os.fspath(library_root or DEFAULT_LIBRARY)
            )
        else:
            # Older optional binaries retain their supported explicit query API.
            metadata["initial_models"] = load_initial_models(
                validated, root=library_root or DEFAULT_LIBRARY
            )
            self._handle = engine.bootstrap(metadata)
        self._config = validated
        self._mode = mode
        self._run_index = 0
        self._report = engine.run(self._handle, 0, "", {})

    @classmethod
    def from_experiment(cls, experiment):
        """Copy an existing ordinary experiment into a native-owned session."""
        obj = cls.__new__(cls)
        obj._attach(experiment, _engine_module())
        return obj

    @classmethod
    def restore(cls, state, mode=None):
        """Restore a logical checkpoint through the ordinary compatibility path."""
        return cls.from_experiment(Experiment.restore(state, mode=mode))

    @classmethod
    def restore_file(cls, path, mode=None):
        """Decode and restore a checkpoint in C++, without constructing Python learners."""
        engine = _engine_module()
        cls._require_artifact_api(engine)
        if mode is not None:
            _validate_mode(mode)
        obj = cls.__new__(cls)
        obj._engine = engine
        obj._handle = engine.restore_file(os.fspath(path), mode or "")
        obj._adopt_description()
        return obj

    @staticmethod
    def _require_artifact_api(engine):
        if getattr(engine, "artifact_api_version", 0) < 1:
            raise RuntimeError(
                "Rebuild the C++ engine to enable native artifact handling"
            )

    def _adopt_description(self):
        metadata = self._engine.describe(self._handle)
        validate(metadata["config"])
        self._config = metadata["config"]
        self._mode = metadata["mode"]
        self._run_index = metadata["run_index"]
        self._report = self._engine.run(self._handle, 0, "", {})
        return metadata

    def describe(self):
        """Return setup metadata/provenance, without copying live weights or world state."""
        self._require_artifact_api(self._engine)
        return self._engine.describe(self._handle)

    # Explicit keyword controls mirror the CLI and preserve discoverable defaults.
    # pylint: disable-next=too-many-arguments
    def set_training_device(
        self,
        device="cpu",
        *,
        workspace_mb=256,
        precision="fp64",
        profile=False,
        inference="auto",
        optimizer="cpu",
        library=None,
    ):
        """Select transient native dense training; CPU arrays/artifacts remain authoritative.

        Only minibatch physical-network forward/backward moves to CUDA. Native
        objectives, late adjustments, Adam, inference and world execution stay C++.
        Explicit library injection also supports clearly labeled CPU-oracle tests.
        """
        if device not in ("cpu", "cuda"):
            raise ValueError("Device must be cpu or cuda")
        if device == "cpu":
            if getattr(self._engine, "cuda_training_api_version", 0) >= 1:
                self._engine.set_training_device(self._handle, {"device": "cpu"})
            return self.training_device_status()
        if getattr(self._engine, "cuda_training_api_version", 0) < 1:
            raise RuntimeError("Rebuild the native engine to enable C++ CUDA training")
        if precision not in ("fp64", "fp32"):
            raise ValueError("CUDA precision must be fp64 or fp32")
        if (
            isinstance(workspace_mb, bool)
            or not isinstance(workspace_mb, int)
            or not 1 <= workspace_mb <= 4096
        ):
            raise ValueError("CUDA workspace_mb must be an integer from 1 to 4096")
        if not isinstance(profile, bool):
            raise ValueError("CUDA profile must be boolean")
        if inference not in ("auto", "cpu"):
            raise ValueError("Native CUDA currently keeps inference on CPU")
        if optimizer != "cpu":
            raise ValueError(
                "Native CUDA currently keeps Adam on CPU; use --cuda-optimizer cpu"
            )
        selected = library or os.environ.get("WTF_CUDA_LIBRARY")
        if selected is None:
            selected = Path(__file__).parents[1] / "native" / "_cuda_dqn.so"
        options = {
            "device": "cuda",
            "precision": precision,
            "workspace_mb": workspace_mb,
            "profile": profile,
            "library": str(Path(selected).expanduser().resolve()),
        }
        return self._engine.set_training_device(self._handle, options)

    def training_device_status(self):
        """Read counters without projecting worlds, brains or optimizer arrays."""
        if getattr(self._engine, "cuda_training_api_version", 0) < 1:
            return {"backend": "cpu", "actual_cuda": False}
        return self._engine.training_device_status(self._handle)

    def configure_recording(self, recording=None, *, freeze_brains=False):
        """Apply only permitted capture/frozen-evaluation startup controls."""
        self._require_artifact_api(self._engine)
        candidate = copy.deepcopy(self._config)
        if recording is not None:
            candidate["recording"] = copy.deepcopy(recording)
            validate(candidate)
        if not isinstance(freeze_brains, bool) or (
            freeze_brains and self.mode != "evaluate"
        ):
            raise ValueError("--freeze-brains requires --mode evaluate")
        self._engine.configure_recording(self._handle, recording, freeze_brains)
        self._config = candidate

    def load_consequences(self, path):
        """Import compatible published knowledge before native execution/capture."""
        self._require_artifact_api(self._engine)
        self._engine.consequences_file(self._handle, os.fspath(path))

    # Independent output controls mirror the existing CLI/storage contract.
    # pylint: disable-next=too-many-arguments
    def begin_artifacts(
        self,
        folder,
        *,
        storage_options=None,
        recording=None,
        checkpoint_format="binary",
        save_brains=True,
        library_root=None,
        manifest=None,
    ):
        """Start native-owned recording, retention and exports; retain only a handle in Python."""
        self._require_artifact_api(self._engine)
        if recording is None:
            # Resolving capture controls is configuration work, not artifact IO.
            # pylint: disable=import-outside-toplevel
            from wtf.storage.recording import settings

            recording = settings(self._config, self.mode)
        if checkpoint_format not in ("binary", "compact", "json"):
            raise ValueError("Unknown checkpoint format")
        options = {
            "folder": os.fspath(folder),
            "storage_options": dict(
                self._config["experiment"]
                if storage_options is None
                else storage_options
            ),
            "recording": recording,
            "checkpoint_format": checkpoint_format,
            "save_brains": bool(save_brains),
            "library_root": None if library_root is None else os.fspath(library_root),
            "label": os.path.basename(os.fspath(folder)),
            "manifest": manifest,
        }
        report = self._engine.artifact_begin(self._handle, options)
        self._report = dict(report)
        self._run_index = report["run_index"]
        return report

    def advance_artifacts(self, steps=250):
        """Execute and save in C++; return a small progress report without model exports."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        report = self._engine.artifact_advance(self._handle, steps)
        self._report = dict(report)
        self._run_index = report["run_index"]
        return report

    def close_artifacts(self, *, completed=False):
        """Commit valid native recording chunks and mark completion/interruption."""
        report = self._engine.artifact_close(self._handle, completed)
        if report is not None:
            self._report = dict(report)
            self._run_index = report["run_index"]
        return report

    def write_checkpoint(self, path, *, shared_metadata=False):
        """Write a compatible recovery artifact directly from native owners."""
        self._require_artifact_api(self._engine)
        self._engine.checkpoint_file(self._handle, os.fspath(path), shared_metadata)

    def _attach(self, experiment, engine):
        # This boundary validates transient controls that config cannot describe.
        # pylint: disable=protected-access
        # Native execution cannot preserve subclass step or checkpoint overrides.
        # pylint: disable=unidiomatic-typecheck
        if type(experiment) is not Experiment or _has_python_overrides(experiment):
            raise ValueError("The C++ engine requires an ordinary Experiment")
        _validate_mode(experiment.mode)
        # Compiled execution cannot dispatch user-installed Python hooks.
        # Mutating a detached query remains supported; custom execution uses
        # the Python engine instead of silently changing its behavior here.
        if type(experiment.world) is not World or _has_python_overrides(
            experiment.world
        ):
            raise ValueError("The C++ engine does not support Python world overrides")
        for brain in experiment.brains.values():
            _validate_policy(brain)
        _validate_runtime_owners(experiment)
        if experiment.brain_precision != "float32" or any(
            brain.config["type"] != "gep" and precision_of(brain) != "float32"
            for brain in experiment.brains.values()
        ):
            raise ValueError("The C++ engine requires FP32-stored brains")
        if experiment._cuda_training is not None:
            raise ValueError("The C++ engine does not support CUDA training")
        _validate_existing_observations(experiment)
        payload = {
            "checkpoint": _pack_import_models(experiment.checkpoint()),
            "observations": {
                str(animal_id): list(observation)
                for animal_id, observation in experiment.observations.items()
            },
            "signatures": {
                str(animal_id): model_signature(brain.config, brain.actions)
                for animal_id, brain in experiment.brains.items()
            },
        }
        handle = engine.create(payload)
        self._engine = engine
        self._handle = handle
        self._config = copy.deepcopy(experiment.config)
        self._run_index = experiment.run_index
        self._mode = experiment.mode
        self._report = {
            "tick": experiment.world.tick,
            "finished_run": experiment.finished_run,
            "total_updates": experiment.total_updates,
            "early_stopped": experiment.early_stopping.stopped,
        }

    def run(self, steps=None, capture_path=None, options=None):
        """Run up to ``steps`` native steps, stopping at the episode boundary.

        ``None`` runs the remaining episode. Capture and execution options are
        passed to C++ in the same call; reporting does not export full state.
        """
        if steps is not None and (
            isinstance(steps, bool) or not isinstance(steps, int) or steps < -1
        ):
            raise ValueError("steps must be a nonnegative integer, -1, or None")
        if options is not None and not isinstance(options, dict):
            raise TypeError("options must be a dictionary or None")
        path = "" if capture_path is None else os.fspath(capture_path)
        if not isinstance(path, str):
            raise TypeError("capture_path must be a text filesystem path")
        report = self._engine.run(
            self._handle,
            -1 if steps is None else steps,
            path,
            {} if options is None else copy.deepcopy(options),
        )
        self._report = dict(report)
        return copy.deepcopy(self._report)

    def checkpoint(self):
        """Export the native session as a complete ordinary logical checkpoint."""
        return self._engine.checkpoint(self._handle)

    def to_python(self):
        """Construct an independent ordinary Experiment for queries or handoff."""
        return Experiment.restore(self.checkpoint())

    def query(self):
        """Return the same detached query copy as ``to_python``."""
        return self.to_python()

    def snapshot(self, diagnostics=False):
        """Query native world state, optionally including policy diagnostics."""
        return self._engine.snapshot(self._handle, diagnostics)

    def next_run(self, *, champion_artifacts=None):
        """Initialize the next native episode, retaining file-export provenance.

        File writers may supply updated champion artifact metadata; native model,
        optimizer, physical and random state remain authoritative.
        """
        if not self.finished_run or self.done:
            return False
        handle = self._engine.next_run(self._handle, champion_artifacts)
        if handle is None:
            return False
        self._handle = handle
        self._run_index += 1
        self._report = self._engine.run(handle, 0, "", {})
        return True

    @property
    def config(self):
        """Return a detached copy of the configured experiment."""
        return copy.deepcopy(self._config)

    @property
    def mode(self):
        """Return the session's execution mode."""
        return self._mode

    @property
    def run_index(self):
        """Return the zero-based episode index without exporting state."""
        return self._run_index

    @property
    def finished_run(self):
        """Return whether the current native episode has finished."""
        return bool(self._report["finished_run"])

    @property
    def done(self):
        """Return whether all configured episodes have finished."""
        if "done" in self._report:
            return bool(self._report["done"])
        return self.finished_run and (
            self._run_index + 1 >= self._config["experiment"]["runs"]
            or self._report.get("early_stopped", False)
        )

    @property
    def total_updates(self):
        """Return cumulative learning work from the cheap native report."""
        return self._report["total_updates"]

    @property
    def observations(self):
        """Query detached observations using ordinary integer animal IDs."""
        return {
            int(animal_id): observation
            for animal_id, observation in self._engine.observations(
                self._handle
            ).items()
        }

    @property
    def world(self):
        """Restore and return a detached Python World query copy."""
        return self.to_python().world

    @property
    def brains(self):
        """Restore and return detached Python brain query copies."""
        return self.to_python().brains
