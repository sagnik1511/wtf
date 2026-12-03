"""Read-only matching explanations for compact non-neural experience policies."""

import copy
import math

from wtf.learning.gep import GEPBrain, settings as gep_settings


def prepare_gep(model, max_parameters):
    """Load only bounded private champion cases; species banks stay in checkpoints."""
    # Local imports prevent inspection from eagerly importing controller dispatch.
    # pylint: disable=import-outside-toplevel
    from wtf.learning.brains import model_signature

    signature = model["signature"]
    config = signature.get("gep_config")
    if not isinstance(config, dict) or config.get("type") != "gep":
        raise ValueError("Missing experience policy configuration")
    actions = signature["actions"]
    if model_signature(config, actions) != signature:
        raise ValueError("Incompatible experience model signature")
    parameters = model.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != {"memory"}:
        raise ValueError("Invalid experience model parameters")
    memory = parameters["memory"]
    rows = memory.get("rows") if isinstance(memory, dict) else None
    if not isinstance(rows, list) or len(rows) > 8192:
        raise ValueError("Invalid or oversized experience memory")
    if any(
        not isinstance(row, dict) or not isinstance(row.get("state"), list)
        for row in rows
    ):
        raise ValueError("Invalid experience memory rows")
    count = sum(len(row["state"]) + 7 for row in rows)
    if count > max_parameters:
        raise ValueError("Oversized experience explanation memory")
    if not isinstance(config.get("gep", {}), dict):
        raise ValueError("Invalid GEP policy settings")
    try:
        gep_settings(config)
    except (TypeError, KeyError, OverflowError) as error:
        raise ValueError("Invalid GEP policy settings") from error
    brain = GEPBrain(copy.deepcopy(config), list(actions), 0, 0)
    brain.load_parameters(parameters)
    return {
        "signature": copy.deepcopy(signature),
        "gep_brain": brain,
        "parameters": count,
        "layers": [],
    }


def explain_gep(model, features, labels, action=None, mask=None):
    """Explain exact case matching without inventing neural sensitivity/routes."""
    # Type checks deliberately reject boolean observation values.
    # pylint: disable=unidiomatic-typecheck,import-outside-toplevel

    signature = model["signature"]
    if len(features) != signature["inputs"] or any(
        type(value) not in (int, float) or not math.isfinite(value)
        for value in features
    ):
        raise ValueError("Missing, incompatible or non-finite recorded observations")
    actions = signature["actions"]
    if action is not None and action not in actions:
        raise ValueError("Unknown explanation action")
    if mask is not None and not isinstance(mask, dict):
        raise ValueError("Invalid explanation action mask")
    valid = [mask is None or mask.get(name, True) is not False for name in actions]
    if not any(valid):
        raise ValueError("No available explanation action")
    brain = model["gep_brain"]
    evidence = brain.explain(features)
    scores = {row["action"]: row["score"] for row in evidence["matches"]}
    target = action or max(
        (name for i, name in enumerate(actions) if valid[i]), key=scores.__getitem__
    )
    return {
        "algorithm": "gep",
        "aggregate_scene": "gep_scene" in signature,
        "target": target,
        "policy": False,
        "outputs": [
            {"action": name, "score": scores[name], "masked": not valid[i]}
            for i, name in enumerate(actions)
        ],
        "features": [
            {"index": i, "label": name, "value": value}
            for i, (name, value) in enumerate(zip(labels, features))
        ],
        "gep": evidence,
        "policy_inputs": len(features),
        "top_features": [],
        "layers": [],
        "edges": [],
        "gates": None,
        "recurrent_reset": False,
        "critic_separate": False,
        "parameters": model["parameters"],
        "method": "similarity-weighted private experience returns; no neural gradients",
        "quantiles": None,
    }
