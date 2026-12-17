"""One delineator identity for every comparison.

The digest is the only comparison key. Callers keep comparing the digest.
STA-366 adds the onnxruntime version, graph optimization level, thread count,
CPU class, the MLAS class scheme, and the neurokit2, scipy, and adapter
revisions (R12, A1, C1).

STA-385 keeps only the fields that strategy runs on. Ground truth is strategy,
package, and adapter. NeuroKit adds neurokit2, scipy, and numpy. OpenECG keeps
the full session. Other fields are dropped from the digest, not stored as
empty strings. Empty legacy copies of those fields are normalised here, once,
when an identity is read.
"""

from __future__ import annotations

from typing import Any, Mapping

from ecgpipeline.content_hash import GROUND_TRUTH_DELINEATORS
from ecgpipeline.portable_paths import full_digest

# One string for the delineation adapter. The stage key
# (evaluation.setup.ENGINE_REVISIONS) and the identity digest both read it.
# Assigning that dict key calls set_delineation_adapter_revision so the digest
# moves with the stage key. This module does not import evaluation.
DELINEATION_ADAPTER_REVISION = "beat-ir-2"


def set_delineation_adapter_revision(value: str) -> None:
    global DELINEATION_ADAPTER_REVISION
    DELINEATION_ADAPTER_REVISION = str(value)


COMPARISON_FIELDS = (
    "strategy",
    "package_version",
    "model_sha256",
    "pin_sha",
    "onnxruntime_version",
    "graph_optimization_level",
    "thread_count",
    "cpu_class",
    "cpu_class_scheme",
    "neurokit2_version",
    "scipy_version",
    "adapter_revision",
)

# Ground truth reads annotations. NeuroKit's floats also move with scipy and numpy.
GROUND_TRUTH_FIELDS = ("strategy", "package_version", "adapter_revision")
NEUROKIT_FIELDS = GROUND_TRUTH_FIELDS + ("neurokit2_version", "scipy_version", "numpy_version")
OPENECG_FIELDS = COMPARISON_FIELDS
_EXTRA_FIELDS = ("numpy_version",)
_NEUROKIT_STRATEGIES = frozenset({"NeurokitProminence", "NeurokitDwt"})
_GROUND_TRUTH_STRATEGIES = GROUND_TRUTH_DELINEATORS

_PIN_FIELDS = ("source", "package", "licence", "model_sha256", "resource")
REFUSAL_TYPE = "delineator_identity_mismatch"


class DelineatorIdentityMismatch(ValueError):
    """Two evaluations recorded different delineator identities."""

    def __init__(self, left: Mapping[str, Any], right: Mapping[str, Any], fields: list[str]) -> None:
        self.left_identity = dict(left)
        self.right_identity = dict(right)
        self.differing_fields = list(fields)
        names = ", ".join(self.differing_fields) or "digest"
        super().__init__(f"delineator identity does not match ({names})")

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": REFUSAL_TYPE,
            "left_identity": dict(self.left_identity),
            "right_identity": dict(self.right_identity),
            "differing_fields": list(self.differing_fields),
        }


def _text(value: Any) -> str:
    return str(value or "").strip()


def _first(*values: Any) -> str:
    for value in values:
        text = _text(value)
        if text:
            return text
    return ""


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def pin_sha(pin: Mapping[str, Any] | None) -> str:
    """Digest of the pin the setup already stored. An empty pin has no sha."""
    if not isinstance(pin, Mapping):
        return ""
    body = {name: _text(pin.get(name)) for name in _PIN_FIELDS}
    if not any(body.values()):
        return ""
    return full_digest(body)


def _is_identity_body(record: Mapping[str, Any]) -> bool:
    return "delineator" not in record and "metadata" not in record and all(name in record for name in COMPARISON_FIELDS)


def dependency_fields(strategy: str) -> tuple[str, ...]:
    """Fields that participate in this strategy's identity digest."""
    name = _text(strategy)
    if name in {"OpenEcg", "openecg"}:
        return OPENECG_FIELDS
    if name in _NEUROKIT_STRATEGIES:
        return NEUROKIT_FIELDS
    if name in _GROUND_TRUTH_STRATEGIES or not name:
        return GROUND_TRUTH_FIELDS
    raise ValueError(f"unknown delineator strategy {name}")


def _known_fields() -> tuple[str, ...]:
    return (*COMPARISON_FIELDS, *_EXTRA_FIELDS)


def _normalized_fields(record: Mapping[str, Any]) -> dict[str, str]:
    body = {name: _text(record.get(name)) for name in _known_fields()}
    if body["model_sha256"]:
        body["model_sha256"] = body["model_sha256"].lower()
    return body


def _pick(name: str, *sources: Mapping[str, Any]) -> str:
    return _first(*(source.get(name) for source in sources))


def _components(source: Mapping[str, Any] | None) -> dict[str, str]:
    record = _mapping(source)
    nested = _mapping(record.get("delineator_identity") or _mapping(record.get("metadata")).get("delineator_identity"))
    if _is_identity_body(record):
        return _normalized_fields(record)
    if _is_identity_body(nested):
        return _normalized_fields(nested)
    metadata = _mapping(record.get("metadata"))
    delineator = _mapping(record.get("delineator") or metadata.get("delineator"))
    provenance = _mapping(delineator.get("provenance") or record.get("provenance") or metadata.get("provenance"))
    sources = (record, delineator, provenance, metadata, nested)
    strategy = _first(
        record.get("used_strategy"),
        delineator.get("used_strategy"),
        delineator.get("strategy"),
        record.get("strategy"),
        metadata.get("delineation_strategy"),
        nested.get("strategy"),
    )
    package = _first(delineator.get("package_version"), record.get("package_version"), provenance.get("package"), nested.get("package_version"))
    model = _first(
        delineator.get("model_sha256"),
        provenance.get("model_sha256"),
        delineator.get("model_checksum"),
        record.get("model_sha256"),
        record.get("model_checksum"),
        nested.get("model_sha256"),
    )
    pin = _first(delineator.get("pin_sha"), record.get("pin_sha"), nested.get("pin_sha")) or pin_sha(provenance)
    body = {
        "strategy": strategy,
        "package_version": package,
        "model_sha256": model.lower() if _text(model) else "",
        "pin_sha": pin,
    }
    for name in _known_fields():
        if name in body:
            continue
        body[name] = _pick(name, *sources)
    return body


def normalize_identity_fields(raw: Mapping[str, Any]) -> dict[str, str]:
    """One strategy's dependencies, read once.

    Fields the strategy does not run on are omitted, whether the stored copy
    filled them or left them empty. A legacy ``mlas-1.21`` scheme is read as
    the current scheme name. The rename did change two labels. ``arm64+neon``
    used to mean every arm64 machine and now means a probed machine with no
    SME and no SVE. ``x86_64+avx2`` used to be written without reading
    AVX-VNNI and now means that bit was read and is off. Under ``mlas-1.21``
    those two labels are therefore read as ``arm64+neon+unknown`` and
    ``x86_64+avx2+unknown-vnni``. The other labels still mean what they meant.
    """
    from delineation.cpu_class import LEGACY_CPU_CLASS_SCHEMES, cpu_class_scheme

    strategy = _text(raw.get("strategy"))
    body = {name: _text(raw.get(name)) for name in dependency_fields(strategy)}
    if body.get("model_sha256"):
        body["model_sha256"] = body["model_sha256"].lower()
    scheme = body.get("cpu_class_scheme")
    if scheme in LEGACY_CPU_CLASS_SCHEMES:
        body["cpu_class_scheme"] = cpu_class_scheme()
        cpu = body.get("cpu_class")
        if cpu == "arm64+neon":
            body["cpu_class"] = "arm64+neon+unknown"
        elif cpu == "x86_64+avx2":
            body["cpu_class"] = "x86_64+avx2+unknown-vnni"
    return body


def delineator_identity(source: Mapping[str, Any] | None) -> dict[str, str]:
    """Dependency fields and their digest. The digest is the only comparison key."""
    body = normalize_identity_fields(_components(source))
    body["digest"] = full_digest(dict(body))
    return body


def _compare_names(left_id: Mapping[str, str], right_id: Mapping[str, str]) -> list[str]:
    names = [name for name in dependency_fields(left_id.get("strategy", "")) if name in left_id or name in right_id]
    for name in right_id:
        if name != "digest" and name not in names:
            names.append(name)
    return names


def differing_fields(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    try:
        left_id = delineator_identity(left)
        right_id = delineator_identity(right)
    except ValueError:
        return ["strategy"]
    return [name for name in _compare_names(left_id, right_id) if left_id.get(name, "") != right_id.get(name, "")]


def cpu_class_is_unknown(value: Any) -> bool:
    """True when the tier was not read. Equal unknown strings still match."""
    return "+unknown" in _text(value)


def _stored_side(record: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(record, Mapping):
        return {"strategy": ""}
    return {"strategy": _text(record.get("strategy"))}


def identity_caveats(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> list[str]:
    """Caveats that do not refuse. An unmeasured CPU class is one of them."""
    flags: list[str] = []
    for record in (left, right):
        try:
            ident = delineator_identity(record)
        except ValueError:
            continue
        if cpu_class_is_unknown(ident.get("cpu_class")):
            flags.append("cpu_class_unmeasured")
            break
    return flags


def identity_refusal(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> DelineatorIdentityMismatch | None:
    """Typed refusal naming both identities. Equal fields, including ``+unknown``, return None.

    A strategy this code does not know, such as a legacy ``neurokit`` record,
    is a refusal. It is not a ``ValueError``.
    """
    try:
        left_id = delineator_identity(left)
        right_id = delineator_identity(right)
    except ValueError:
        return DelineatorIdentityMismatch(_stored_side(left), _stored_side(right), ["strategy"])
    named = differing_fields(left_id, right_id)
    if not named:
        return None
    return DelineatorIdentityMismatch(left_id, right_id, named)
