"""Thin native CLI scheduling, with explicit legacy projection helpers.

The artifact job owns execution and IO. Python validates controls and displays
small reports; ``advance`` remains an opt-in compatibility helper for callers
that explicitly request a Python projection.
"""

# The native CLI deliberately mirrors the reference CLI option names/validation.
# pylint: disable=duplicate-code
import json
from pathlib import Path

from wtf.experiment.native import NativeExperiment


class NativeBatchError(RuntimeError):
    """Retain the authoritative session when a batch or artifact transfer fails."""

    def __init__(self, native, error):
        super().__init__(f"Native batch failed: {error}")
        self.native = native


def _step_budget(experiment, storage_options, save_brains):
    """End a batch at the next requested checkpoint or champion-save boundary."""
    tick = experiment.world.tick
    remaining = experiment.config["world"]["max_steps"] - tick
    limits = [250, remaining]
    intervals = [storage_options.get("checkpoint_every_steps", 500)]
    if save_brains and experiment.mode == "train":
        intervals.append(storage_options.get("brain_save_every_steps", 250))
    for interval in intervals:
        if interval:
            limits.append(interval - tick % interval)
    return max(1, min(limits))


# The CLI boundary supplies the existing artifact owners and its private spool.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def advance(experiment, native, recorder, storage_options, save_brains, spool_path):
    """Execute one C++ batch and return its Python projection and new metrics.

    ``spool_path`` must be a fresh path in the caller's private temporary folder.
    Prepared native frames are streamed into the recorder and then removed. On
    failure, ``NativeBatchError.native`` permits checkpointing the live session;
    partially transferred recorder output must not be retried as a fresh batch.
    """
    old_tick = experiment.world.tick
    if native is None:
        native = NativeExperiment.from_experiment(experiment)
    recording = recorder is not None and recorder.run is not None
    path = Path(spool_path)
    if path.exists():
        raise FileExistsError(
            f"Refusing to reuse an existing native frame spool: {path}"
        )
    try:
        report = native.run(
            _step_budget(experiment, storage_options, save_brains),
            capture_path=path if recording else None,
            options=recorder.options if recording else None,
        )
        if recording and path.exists():
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        recorder.capture_frame(json.loads(line))
        projection = native.to_python()
        projection.last_record = report.get("last_record")
        metrics = [row for row in projection.history if row["tick"] > old_tick]
        return projection, native, metrics
    except Exception as error:
        raise NativeBatchError(native, error) from error
    finally:
        path.unlink(missing_ok=True)


def _storage_options(config, args):
    """Resolve requested output retention before any native file is opened."""
    # CLI floating options must reject NaN/inf before entering native retention.
    # pylint: disable=import-outside-toplevel
    import math

    options = dict(config["experiment"])
    for name in (
        "checkpoint_keep_last",
        "checkpoint_every_steps",
        "brain_keep_last",
        "brain_save_every_steps",
        "brain_save_min_score_delta",
    ):
        value = getattr(args, name)
        if value is not None:
            if value < 0 or not math.isfinite(value):
                raise ValueError(
                    name.replace("_", "-") + " must be nonnegative and finite"
                )
            options[name] = value
    if args.self_contained_checkpoints:
        options["checkpoint_shared_metadata"] = False
    elif args.shared_checkpoint_metadata:
        options["checkpoint_shared_metadata"] = True
    return options


def _progress_view(report, config):
    """Adapt a tiny native status report for tqdm; never restore a World/brain."""
    # The progress adapter is local to the explicit CLI scheduling boundary.
    # pylint: disable=import-outside-toplevel
    from types import SimpleNamespace

    metrics = report["last_record"]
    return SimpleNamespace(
        config=config,
        run_index=report["run_index"],
        finished_run=report["finished_run"],
        last_record=metrics,
        world=SimpleNamespace(
            tick=report["tick"],
            animals=(None,) if report["population"] else (),
            metrics=lambda: metrics,
        ),
    )


def run_cli(native, args):
    """Python schedules native IO batches and renders status; all files stay native."""
    # This boundary resolves one immutable job request and retains a tiny progress view.
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    # Optional CLI-only imports do not make the public native API import tqdm eagerly.
    # pylint: disable=import-outside-toplevel
    from datetime import datetime, timezone
    import platform
    import sys
    import uuid
    from wtf.progress import RunProgress
    from wtf.storage.recording import DEFAULT_RECORDING, settings

    if args.resume and args.consequence_update_schedule is not None:
        raise ValueError("--consequence-update-schedule cannot override exact resume")
    if args.resume and args.consequences_from is not None:
        raise ValueError("--consequences-from cannot replace exact-resume knowledge")
    if getattr(args, "device", "cpu") == "cuda":
        if getattr(args, "cuda_batch_agents", 64) != 64:
            raise ValueError(
                "--cuda-batch-agents applies to the Python CUDA engine; "
                "native batches one private learner's samples"
            )
        status = native.set_training_device(
            "cuda",
            precision=args.cuda_precision,
            workspace_mb=args.cuda_workspace_mb,
            profile=args.cuda_profile,
            inference=args.cuda_inference,
            optimizer=args.cuda_optimizer or "cpu",
        )
        print(f"Experimental native accelerator: {status}", file=sys.stderr)
    metadata = native.describe()
    config = metadata["config"]
    controls = dict(config.get("recording", DEFAULT_RECORDING))
    if args.recording_profile is not None:
        if native.mode != "train" and args.recording_profile != "full":
            raise ValueError(
                "compact and training-only recording profiles require train mode"
            )
        controls["profile"] = args.recording_profile
    if args.record_last_episodes is not None:
        controls["record_last_episodes"] = args.record_last_episodes
    if args.recording_profile is not None or args.record_last_episodes is not None:
        native.configure_recording(controls, freeze_brains=args.freeze_brains)
        config["recording"] = controls
    elif args.freeze_brains:
        native.configure_recording(freeze_brains=True)
    if args.consequences_from is not None:
        native.load_consequences(args.consequences_from)
    storage = _storage_options(config, args)
    recording = settings(config, native.mode)
    if args.no_record:
        recording["enabled"] = False
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = args.output / f'{config["name"]}_{stamp}_{uuid.uuid4().hex[:6]}'
    manifest = {
        "engine": "cpp",
        "mode": native.mode,
        "python": sys.version,
        "platform": platform.platform(),
        "resumed_from": str(args.resume) if args.resume else None,
        "initialized_from": metadata["initialized_from"],
        "randomization_seed": metadata["randomization_seed"],
        "checkpoint_version": (
            4
            if args.checkpoint_format == "binary"
            and storage.get("checkpoint_shared_metadata", False)
            else {"json": 1, "compact": 2, "binary": 3}[args.checkpoint_format]
        ),
        "storage_policy": storage,
        "checkpoint_format": args.checkpoint_format,
        "observation_version": max(
            config["brains"][s["brain"]].get("observation_version", 1)
            for s in config["species"].values()
        ),
        "guard_lineage_chaining": metadata["guard_lineage_chaining"],
        "promote_only_improved": metadata["promote_only_improved"],
        "early_stopping": config["experiment"].get("early_stopping"),
        "freeze_evaluation_brains": args.freeze_brains
        or metadata["freeze_evaluation_brains"],
        "recording_profile": recording["profile"],
        "recording_settings": recording,
        "playback_recording": recording["enabled"],
    }
    accelerator = native.training_device_status()
    if accelerator.get("backend") != "cpu":
        manifest["training_accelerator"] = accelerator
    progress = RunProgress(native.mode, enabled=args.progress)
    completed, initialized, shown_run = False, False, None
    try:
        report = native.begin_artifacts(
            folder,
            storage_options=storage,
            recording=recording,
            checkpoint_format=args.checkpoint_format,
            save_brains=not args.no_library,
            library_root=args.library_dir,
            manifest=manifest,
        )
        initialized = True
        while not report["done"]:
            previous = report
            report = native.advance_artifacts()
            view = _progress_view(report, config)
            if shown_run != report["run_index"]:
                beginning = dict(report, tick=report["start_tick"], finished_run=False)
                progress.start(
                    _progress_view(beginning, config),
                    metrics=(
                        previous["last_record"]
                        if previous["run_index"] == report["run_index"]
                        else report["last_record"]
                    ),
                )
                shown_run = report["run_index"]
            progress.tick(view)
            ending = report.get("completed_run")
            if ending is not None:
                print(
                    f'Run {ending["run"]} (seed {ending["seed"]}): {ending["metrics"]}',
                    flush=True,
                )
                if ending["early_stopped"]:
                    print(
                        f'Early stopping after run {ending["run"]}: '
                        "no selected champion improvement for "
                        f'{ending["stagnant_runs"]} consecutive runs.',
                        flush=True,
                    )
        completed = True
    finally:
        progress.close()
        if initialized:
            native.close_artifacts(completed=completed)
    print(f"Results: {folder.resolve()}")
    return folder
