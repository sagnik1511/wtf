"""Bounded on-demand archived champion analysis for the playback server."""

from collections import OrderedDict
from copy import deepcopy
import json
import hashlib
import math
from pathlib import Path
from threading import RLock

from wtf.simulation.tracking import scent_contract
from wtf.simulation.social import social_contract
from wtf.inspection.explainability import MAX_PARAMETERS, explain_model, prepare_model
from wtf.storage.model_io import model_path, read_model
from wtf.storage.replay_io import chunk_path, load_chunk

CRITERIA = ("health", "kills", "lifespan", "food", "balanced", "lineage")


def _inside(root, path):
    result = Path(path).resolve()
    if root not in result.parents:
        raise ValueError("Explanation artifact outside recording folder")
    return result


def _stamp(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _model_key(artifact_path, reference):
    if "weights_file" in reference:
        blob = model_path(artifact_path, reference)
        return _stamp(blob), json.dumps(reference, sort_keys=True)
    return (_stamp(artifact_path),)


def _edit_inputs(features, overrides):
    """Validate a bounded independent draft before applying any edits."""
    if not isinstance(overrides, list) or len(overrides) > min(len(features), 2048):
        raise ValueError(
            "What-if overrides must be a bounded list of index/value pairs"
        )
    changes = []
    seen = set()
    for pair in overrides:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("What-if overrides need index/value pairs")
        index, value = pair
        # Exact types reject booleans as both indices and numeric edits.
        # pylint: disable=unidiomatic-typecheck
        valid_index = (
            type(index) is int and 0 <= index < len(features) and index not in seen
        )
        valid_value = (
            type(value) in (int, float) and -1 <= value <= 1 and math.isfinite(value)
        )
        if not valid_index or not valid_value:
            raise ValueError(
                "What-if overrides need unique valid indices and finite values between -1 and 1"
            )
        seen.add(index)
        changes.append({"index": index, "original": features[index], "value": value})
    for row in changes:
        features[row["index"]] = row["value"]
    return {"overrides": changes} if changes else None


def _intervention(features, feature, value, overrides):
    """Apply legacy or grouped edits to a private observation copy only."""
    # Exact types preserve legacy rejection of boolean numeric inputs.
    # pylint: disable=unidiomatic-typecheck
    intervention = None
    if overrides is not None:
        if feature is not None or value is not None:
            raise ValueError("Use either one input override or multiple overrides")
        intervention = _edit_inputs(features, overrides)
    if feature is not None or value is not None:
        if (
            type(feature) is not int
            or not 0 <= feature < len(features)
            or type(value) not in (float, int)
            or not math.isfinite(value)
            or not -1 <= value <= 1
        ):
            raise ValueError(
                "What-if needs a valid feature index and a finite value between -1 and 1"
            )
        intervention = {
            "index": feature,
            "original": features[feature],
            "value": value,
        }
        features[feature] = value
    return intervention


class ExplanationStore:
    """Two packed models / one million parameters total; two tiny frame contexts.

    Cache keys include recording/run/frame/animal and artifact/blob/chunk stat
    identities. Two small artifact headers reference only resident model keys.
    Never retain a decoded replay chunk or cache mutable inference.
    """

    # This record/owner deliberately keeps its related fields and lifecycle operations
    # together without artificial wrappers.
    # pylint: disable=too-few-public-methods

    def __init__(self, recordings):
        self.recordings = recordings
        self.models = OrderedDict()
        self.artifacts = OrderedDict()
        self.contexts = OrderedDict()
        self.lock = RLock()

    def _context(self, recording_id, run, frame, animal):

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-locals
        # This internal collaborator intentionally inspects the owning component's
        # private state.
        # pylint: disable=protected-access

        manifest = self.recordings.metadata(recording_id)
        entry = next((r for r in manifest["runs"] if r["run"] == run), None)
        if entry is None or not 0 <= frame < entry["frame_count"]:
            raise ValueError("Explanation frame outside recorded run")
        size = manifest["recording"]["frames_per_chunk"]
        index = frame // size
        if not 0 <= index < entry["chunk_count"]:
            raise ValueError("Explanation frame has no committed chunk")
        chunk = chunk_path(self.recordings._folder(recording_id), run, index)
        key = (recording_id, run, frame, animal, _stamp(chunk))
        with self.lock:
            if key in self.contexts:
                self.contexts.move_to_end(key)
                return manifest, self.contexts[key]
        frames = load_chunk(chunk)
        local = frame % size
        body = next((a for a in frames[local]["animals"] if a["id"] == animal), None)
        if body is None:
            raise ValueError("Selected animal is absent at this frame")
        diagnostic = None
        for offset in range(local, -1, -1):
            previous = frames[offset]
            if "diagnostics" in previous:
                diagnostic = previous["diagnostics"].get(str(animal))
                break
        if diagnostic is None or not diagnostic.get("features"):
            raise ValueError(
                "No recorded observation for this animal; enable recording diagnostics"
            )
        context = {
            "body": {k: body.get(k) for k in ("id", "species", "sex")},
            "diagnostic": diagnostic,
            "tick": frames[local]["tick"],
        }
        del frames
        with self.lock:
            self.contexts[key] = context
            while len(self.contexts) > 2:
                self.contexts.popitem(last=False)
        return manifest, context

    def _model(self, artifact_path, artifact):
        reference = artifact["model"]
        key = _model_key(artifact_path, reference)
        with self.lock:
            if key in self.models:
                self.models.move_to_end(key)
                return self.models[key], key
            # Serialize cache misses to bound decompression/preparation peak RAM.
            model = (
                read_model(artifact_path, reference)
                if "weights_file" in reference
                else reference
            )
            prepared = prepare_model(model)
            # The existing immutable cache key already identifies the captured
            # artifact/reference and its file revision; hash metadata once per
            # preparation, never model arrays on every what-if request.
            prepared["model_revision"] = hashlib.sha256(
                json.dumps(key, separators=(",", ":")).encode()
            ).hexdigest()
            while self.models and (
                len(self.models) >= 2
                or sum(m["parameters"] for m in self.models.values())
                + prepared["parameters"]
                > MAX_PARAMETERS
            ):
                self.models.popitem(last=False)
            self.models[key] = prepared
            return prepared, key

    def _archive(self, path, species, sex, criterion):
        """Reuse small headers only while the existing prepared model is resident.

        Two entries, each at most 64 KiB of serialized metadata, hold no model
        arrays or additional model owners. Artifact/blob stat changes or model
        eviction force the ordinary reader; indices stay fresh on every request.
        """
        # Keep the short cache lifecycle together with its bounded admission rule.
        # pylint: disable=too-many-locals
        stamp = _stamp(path)
        with self.lock:
            cached = self.artifacts.get(stamp)
            if cached:
                header, reference, key = cached
                current = _model_key(path, reference) if reference else (stamp,)
                if (
                    current == key
                    and key in self.models
                    and header.get("source", {}).get("species") == species
                    and header.get("source", {}).get("sex") == sex
                    and header.get("criterion") == criterion
                ):
                    self.artifacts.move_to_end(stamp)
                    self.models.move_to_end(key)
                    return header, self.models[key]
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if (
                artifact.get("source", {}).get("species") != species
                or artifact.get("source", {}).get("sex") != sex
            ):
                raise ValueError("Archived champion species/sex mismatch")
            if artifact.get("criterion") != criterion:
                raise ValueError("Archived champion criterion mismatch")
            model, key = self._model(path, artifact)
            header = {
                field: artifact[field]
                for field in ("source", "criterion", "model_generation")
                if field in artifact
            }
            reference = artifact["model"]
            reference = reference if "weights_file" in reference else None
            if len(json.dumps((header, reference))) <= 65536:
                self.artifacts[stamp] = header, reference, key
                while len(self.artifacts) > 2:
                    self.artifacts.popitem(last=False)
            return header, model

    def explain(
        self,
        recording_id,
        run,
        frame,
        animal,
        criterion=None,
        action=None,
        feature=None,
        value=None,
        overrides=None,
        model_revision=None,
    ):
        """Load the requested saved brain and explain it in the supplied context."""

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-arguments
        # pylint: disable=too-many-boolean-expressions
        # pylint: disable=too-many-locals
        # pylint: disable=too-many-positional-arguments
        # Exact types intentionally reject bool/subclass substitutions in persisted
        # numeric contracts.
        # pylint: disable=unidiomatic-typecheck
        # This internal collaborator intentionally inspects the owning component's
        # private state.
        # pylint: disable=protected-access

        if any(type(v) is not int or v < 0 for v in (run, frame, animal)) or run < 1:
            raise ValueError("Invalid explanation run/frame/animal")
        if model_revision is not None and (
            type(model_revision) is not str
            or len(model_revision) != 64
            or any(c not in "0123456789abcdef" for c in model_revision)
        ):
            raise ValueError("Invalid saved-brain revision")
        if criterion is not None and criterion not in CRITERIA:
            raise ValueError("Unknown champion criterion")
        manifest, context = self._context(recording_id, run, frame, animal)
        body, diagnostic = context["body"], context["diagnostic"]
        species, sex = body["species"], body["sex"]
        if sex not in ("male", "female"):
            raise ValueError(
                "Animal sex was not recorded; a matching archive cannot be selected"
            )
        root = self.recordings._folder(recording_id).parent
        index_path = _inside(root, root / "champions" / f"run_{run:04d}.json")
        if not index_path.is_file():
            raise ValueError(
                "No saved champions for this run; record with brain saving enabled"
            )
        index = json.loads(index_path.read_text(encoding="utf-8"))
        entries = [
            e
            for e in index.get("entries", [])
            if e.get("species") == species and e.get("sex") == sex
        ]
        available = [
            c for c in CRITERIA if any(e.get("criterion") == c for e in entries)
        ]
        spec = manifest["config"]["species"][species]
        requested = (
            criterion
            or spec.get("champion_selection_by_sex", {}).get(sex)
            or spec.get("champion_selection", {}).get("criterion")
            or ("lifespan" if spec["diet"] == "resource" else "kills")
        )
        if not criterion and requested not in available and available:
            requested = available[0]
        entry = next((e for e in entries if e.get("criterion") == requested), None)
        if entry is None:
            raise ValueError("No matching species/sex champion for this criterion")
        # Prefer the portable run-local directory, never an arbitrary legacy absolute root.
        directory = _inside(
            root, index_path.parent / index.get("model_directory", index_path.stem)
        )
        path = _inside(directory, directory / entry["file"])
        artifact, model = self._archive(path, species, sex, requested)
        if model_revision is not None and model_revision != model["model_revision"]:
            raise ValueError(
                "Saved brain changed. Reload brain before comparing edited inputs."
            )
        sig = model["signature"]
        template = manifest["config"]["brains"][spec["brain"]]
        if (
            sig["algorithm"] != template["type"]
            or sig.get("observation_version", 1)
            != template.get("observation_version", 1)
            or sig.get("observation_top_k", 1) != template.get("observation_top_k", 1)
            or sig.get("movement_history_steps", 0)
            != template.get("movement_history_steps", 0)
            or scent_contract(sig) != scent_contract(template)
            or social_contract(sig) != social_contract(template)
            or sig.get("consequence_scope", "context")
            != template.get("consequence_scope", "context")
            or sig.get("consequence_observation", False)
            != template.get("consequence_observation", False)
            or (
                sig.get("observation_version", 1) in (7, 8)
                and sig.get("observation_actions")
                != template.get("observation_actions")
            )
            or sig.get("late_consequence", None)
            != (
                {
                    "max_adjustment": template["late_consequence"].get(
                        "max_adjustment", 2.0
                    )
                }
                if "late_consequence" in template
                else None
            )
            or sig["actions"] != spec["allowed_actions"]
        ):
            raise ValueError(
                "Archived model and recorded observation/action contract differ"
            )
        if sig["algorithm"] in ("maskable_ppo", "gep") and (
            not isinstance(diagnostic.get("action_mask"), dict)
            or set(diagnostic["action_mask"]) != set(sig["actions"])
            or any(type(v) is not bool for v in diagnostic["action_mask"].values())
        ):
            raise ValueError("Recorded action mask is missing or incompatible")
        features = list(diagnostic["features"])
        intervention = _intervention(features, feature, value, overrides)
        result = explain_model(model, features, action, diagnostic.get("action_mask"))
        result.update(
            species=species,
            sex=sex,
            animal=animal,
            run=run,
            frame=frame,
            tick=context["tick"],
            diagnostic_tick=diagnostic["tick"],
            criterion=requested,
            available_criteria=available,
            source=deepcopy(artifact.get("source", entry.get("source", {}))),
            model_generation=artifact.get("model_generation"),
            model_revision=model["model_revision"],
            recorded_predictions=diagnostic.get(
                "action_probabilities", diagnostic.get("action_values", {})
            ),
            recorded_policy="action_probabilities" in diagnostic,
            intervention=intervention,
        )
        return result
