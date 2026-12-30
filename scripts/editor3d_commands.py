"""In-memory Editor3D set-transform adapter over the native Scene3D owner.

This module admits one bounded command envelope and delegates its compound
mutation to Scene3D's existing transaction. It does not persist project state.
"""
from __future__ import annotations

from copy import deepcopy
import re

from editor3d_contracts import _definitions
from rig_errors import RigError, finite_json
from scene3d_edit import apply_commands


_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _reject(message, code="EDITOR3D_COMMAND"):
    raise RigError(code, message, stage="editor3d")


def apply_set_transform(graph, library, envelope):
    """Validate, atomically apply, and return inverse local transforms.

    The envelope binds to the current native graph revision and canonical
    digest. Each inline payload is validated as the native transform resource
    before any target is edited. The inverse captures each target's original
    local value once, then orders those values in reverse first-touch order.
    """
    finite_json(envelope)
    if (not isinstance(envelope, dict) or set(envelope) != {
            "schema_version", "expected_revision", "expected_digest", "commands"} or
            type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1 or
            type(envelope["expected_revision"]) is not int or envelope["expected_revision"] < 0 or
            not isinstance(envelope["expected_digest"], str) or
            _DIGEST.fullmatch(envelope["expected_digest"]) is None or
            not isinstance(envelope["commands"], list) or
            not 0 < len(envelope["commands"]) <= 256):
        _reject("Expected a version 1 set-transform envelope with revision, digest and commands.")
    if envelope["expected_revision"] != graph.revision or envelope["expected_digest"] != graph.digest:
        _reject("Scene revision or digest is stale.", "EDITOR3D_CONFLICT")

    from jsonschema import Draft202012Validator
    transform_validator = Draft202012Validator(_definitions()["Transform"])
    commands = []
    original = {}
    order = []
    # Validate and resolve the complete batch before the transaction starts.
    for item in envelope["commands"]:
        if (not isinstance(item, dict) or set(item) != {"operation", "target", "payload"} or
                item["operation"] != "set-transform" or not isinstance(item["target"], str) or
                not isinstance(item["payload"], dict) or set(item["payload"]) != {"transform"}):
            _reject("Malformed set-transform command or payload.")
        target, transform = item["target"], item["payload"]["transform"]
        if not transform_validator.is_valid(transform):
            _reject("Transform payload does not match the native transform contract.",
                    "EDITOR3D_PAYLOAD")
        # SceneGraph owns inherited lock semantics as well as node identity.
        node = graph._editable(target)
        if target not in original:
            original[target] = deepcopy(node["transform"])
            order.append(target)
        commands.append({"operation": "transform", "parameters": {
            "identifier": target, "transform": deepcopy(transform), "space": "local"}})

    committed = apply_commands(graph, library, {"schema_version": 1, "commands": commands})
    inverse = [{"operation": "set-transform", "target": target,
                "payload": {"transform": deepcopy(original[target])}}
               for target in reversed(order)]
    return {"revision": committed["revision"], "result": committed,
            "inverse": inverse}
