"""Fail-closed OpenECG pin check.

The pin is the expected source, package version, licence, and model-byte
sha256. The actual bytes are the resource the installed package loads.
A caller-supplied path is not that file.

``evidence`` in the pin file is a human attestation, not a check this module
runs. ``wheel_sha256`` is recorded there and as a comment in
``requirements.txt``. pip does not enforce that hash, and this runtime check
hashes the ONNX bytes the package loads. It does not hash the wheel or
openecg's Python code.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

OPENECG_STRATEGIES = frozenset({"OpenEcg", "openecg"})
PIN_FIELDS = ("source", "package", "licence", "model_sha256")
MODEL_RESOURCE = "models/codec_v6_int8.onnx"


def is_openecg(strategy: str) -> bool:
    return str(strategy or "").strip() in OPENECG_STRATEGIES


def pin_is_verified(pin: Mapping[str, Any] | None) -> bool:
    if not isinstance(pin, Mapping) or pin.get("verified") is not True:
        return False
    return all(str(pin.get(field) or "").strip() for field in PIN_FIELDS)


def provenance_matches(pin: Mapping[str, Any], actual: Mapping[str, Any] | None) -> bool:
    if not pin_is_verified(pin) or not isinstance(actual, Mapping):
        return False
    return all(str(actual.get(field) or "") == str(pin.get(field) or "") for field in PIN_FIELDS)


def _project_url(meta: Any, label: str) -> str:
    """Parse ``Project-URL: Homepage, https://...`` entries. The label is not the URL."""
    wanted = label.strip().lower()
    entries = []
    getter = getattr(meta, "get_all", None)
    if callable(getter):
        entries = list(getter("Project-URL") or [])
    else:
        raw = meta.get("Project-URL") if hasattr(meta, "get") else None
        if raw:
            entries = [raw]
    for entry in entries:
        text = str(entry or "").strip()
        name, separator, url = text.partition(",")
        if separator and name.strip().lower() == wanted:
            return url.strip()
    return ""


def package_source(meta: Any) -> str:
    """Homepage, then Repository, then the legacy Home-page field."""
    return (
        _project_url(meta, "Homepage")
        or _project_url(meta, "Repository")
        or str(meta.get("Home-page") or "").strip()
    )


def package_licence(meta: Any) -> str:
    """``License-Expression`` on current wheels, ``License`` on older ones."""
    return str(meta.get("License-Expression") or meta.get("License") or "").strip()


def bundled_model_path() -> Any:
    """The file ``openecg`` itself loads. A caller path is not this file."""
    from openecg.deploy import bundled_codec_onnx_path

    return bundled_codec_onnx_path("v6")


def loaded_openecg_provenance() -> dict[str, str]:
    """Version, source, licence, and sha256 of the model file the package loads.

    This reads metadata and file bytes. It does not call ``load_codec_onnx``
    and it does not adopt the installed bytes as the pin.
    """
    import importlib.metadata

    version = importlib.metadata.version("openecg")
    meta = importlib.metadata.metadata("openecg")
    source = package_source(meta)
    licence = package_licence(meta)
    if not source or not licence:
        raise FileNotFoundError("openecg package metadata does not name a source and licence")
    path = bundled_model_path()
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {
        "source": source,
        "package": version,
        "licence": licence,
        "model_sha256": digest,
        "resource": MODEL_RESOURCE,
        "model_path": str(path),
    }


def refusal_reason(
    strategy: str,
    pin: Mapping[str, Any] | None,
    output: Mapping[str, Any] | None,
) -> str | None:
    """Why this OpenECG delineation must not reach mapping, rules, or reasoning."""
    if not is_openecg(strategy):
        return None
    if not pin_is_verified(pin):
        return "OpenECG provenance is not verified"
    if output is None:
        return None
    if str(output.get("status") or "") == "incomplete":
        return str(output.get("reason") or "OpenECG delineation is incomplete")
    used = str(output.get("used_strategy") or "").strip()
    if used != "OpenEcg":
        return "OpenECG used-strategy stamp is missing or is a fallback"
    actual = output.get("provenance") if isinstance(output.get("provenance"), Mapping) else None
    if not provenance_matches(pin or {}, actual):
        return "OpenECG provenance does not match the verified pin"
    return None


def file_sha256(path: Any) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes() if hasattr(path, "read_bytes") else open(path, "rb").read())
    return digest.hexdigest()


# Committed pin. Compared as parsed JSON, never as a hash of the file bytes.
PIN_PATH = Path(__file__).with_name("openecg_pin.json")
PACKAGE_RESOURCE = "models/codec_v6_int8.onnx"
PIN_COMPARE_FIELDS = ("package", "model_sha256", "model_bytes", "resource", "licence", "source")

_PIN_OVERRIDE: dict[str, Any] | None = None
_MEASURED_ONNX: dict[str, Any] | None = None
_MEASURED_BYTES: bytes | None = None
_IDENTITY_CACHE: dict[str, dict[str, str]] = {}


def load_committed_pin() -> dict[str, Any]:
    """Parsed pin record. An empty object is the unverified state, in code."""
    if _PIN_OVERRIDE is not None:
        return dict(_PIN_OVERRIDE)
    import json

    try:
        payload = json.loads(PIN_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def set_pin_override(pin: Mapping[str, Any] | None) -> None:
    """Test seam. ``None`` reads the committed file again."""
    global _PIN_OVERRIDE, _MEASURED_ONNX, _MEASURED_BYTES
    _PIN_OVERRIDE = None if pin is None else dict(pin)
    _MEASURED_ONNX = None
    _MEASURED_BYTES = None
    _IDENTITY_CACHE.clear()


def pin_record_complete(pin: Mapping[str, Any] | None) -> bool:
    if not isinstance(pin, Mapping):
        return False
    required = ("package", "source", "licence", "model_sha256", "resource", "model_bytes", "commit")
    return all(str(pin.get(field) or "").strip() for field in required)


def read_bundled_onnx_bytes() -> bytes:
    """Bytes ``openecg`` ships. The read itself lives in ``OpenEcg.read_bundled_onnx_bytes``."""
    from delineation.delineation_models.OpenEcg import read_bundled_onnx_bytes as read_bytes

    return read_bytes()


def _distribution_version(name: str) -> str:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _ort_version() -> str:
    try:
        from delineation.ort_import import import_onnxruntime

        onnxruntime = import_onnxruntime()
    except ImportError:
        return ""
    return str(getattr(onnxruntime, "__version__", "") or "")


def measure_loaded_onnx() -> dict[str, Any]:
    """Hash the bytes the package actually loads. This does not write the pin.

    The same buffer is kept for ``hashed_model_bytes`` so the session is built
    from the bytes that were compared to the pin.
    """
    global _MEASURED_ONNX, _MEASURED_BYTES
    if _MEASURED_ONNX is not None and _MEASURED_BYTES is not None and _PIN_OVERRIDE is None:
        return dict(_MEASURED_ONNX)
    data = read_bundled_onnx_bytes()
    _MEASURED_BYTES = data
    measured = {
        "package": _distribution_version("openecg"),
        "model_sha256": hashlib.sha256(data).hexdigest().lower(),
        "model_bytes": len(data),
        "resource": f"openecg/{PACKAGE_RESOURCE}",
    }
    if _PIN_OVERRIDE is None:
        _MEASURED_ONNX = dict(measured)
    return measured


def hashed_model_bytes() -> bytes:
    """The buffer ``measure_loaded_onnx`` hashed. One read per pin check."""
    if _MEASURED_BYTES is None:
        measure_loaded_onnx()
    if not isinstance(_MEASURED_BYTES, bytes) or not _MEASURED_BYTES:
        from delineation.errors import DelineatorUnavailable

        raise DelineatorUnavailable(
            "OpenECG model bytes are not available",
            strategy="OpenEcg",
        )
    return _MEASURED_BYTES


def pin_field_mismatches(pin: Mapping[str, Any], measured: Mapping[str, Any]) -> list[str]:
    """Field-by-field compare. Hex is lower case. File bytes of the pin are not hashed."""
    mismatched: list[str] = []
    if str(measured.get("package") or "") != str(pin.get("package") or ""):
        mismatched.append("package")
    pin_sha256 = str(pin.get("model_sha256") or "").strip().lower()
    got_sha256 = str(measured.get("model_sha256") or "").strip().lower()
    if pin_sha256 != got_sha256:
        mismatched.append("model_sha256")
    try:
        expected_bytes = int(pin.get("model_bytes") or 0)
    except (TypeError, ValueError):
        expected_bytes = 0
    if int(measured.get("model_bytes") or 0) != expected_bytes:
        mismatched.append("model_bytes")
    if str(measured.get("resource") or "") != str(pin.get("resource") or ""):
        mismatched.append("resource")
    return mismatched


def _adapter_revision() -> str:
    from delineation.delineator_identity import DELINEATION_ADAPTER_REVISION

    return DELINEATION_ADAPTER_REVISION


def _session_fields(strategy: str) -> dict[str, str]:
    """Runtime fields this strategy actually runs on. Others are omitted, not blank."""
    from delineation.cpu_class import cpu_class, cpu_class_scheme
    from delineation.delineation_models.OpenEcg import GRAPH_OPTIMIZATION_LEVEL, SESSION_THREADS

    name = str(strategy or "").strip()
    fields = {"adapter_revision": _adapter_revision()}
    if name in {"NeurokitProminence", "NeurokitDwt"}:
        fields["neurokit2_version"] = _distribution_version("neurokit2")
        fields["scipy_version"] = _distribution_version("scipy")
        fields["numpy_version"] = _distribution_version("numpy")
    if is_openecg(name):
        fields.update({
            "onnxruntime_version": _ort_version(),
            "graph_optimization_level": GRAPH_OPTIMIZATION_LEVEL,
            "thread_count": str(SESSION_THREADS),
            "cpu_class": cpu_class(),
            "cpu_class_scheme": cpu_class_scheme(),
            "neurokit2_version": _distribution_version("neurokit2"),
            "scipy_version": _distribution_version("scipy"),
        })
    return fields


def current_identity(strategy: str) -> dict[str, str]:
    """Identity of what this process would run. Does not raise and does not adopt local bytes as the pin."""
    from delineation.delineator_identity import delineator_identity

    name = str(strategy or "").strip()
    if name == "ground_truth":
        name = "GroundTruthLudb"
    cache_key = "|".join((
        name,
        str((_PIN_OVERRIDE or {}).get("model_sha256") or ""),
        _adapter_revision(),
    ))
    cached = _IDENTITY_CACHE.get(cache_key)
    if cached is not None and _PIN_OVERRIDE is None:
        return dict(cached)
    fields = _session_fields(name)
    model_sha = ""
    package = fields["adapter_revision"]
    pin_digest = ""
    if name in {"NeurokitProminence", "NeurokitDwt"}:
        package = fields["neurokit2_version"] or fields["adapter_revision"]
    if is_openecg(name):
        package = _distribution_version("openecg")
        pin = load_committed_pin()
        try:
            measured = measure_loaded_onnx()
            model_sha = str(measured.get("model_sha256") or "")
        except Exception:
            model_sha = ""
        from delineation.delineator_identity import pin_sha

        pin_digest = pin_sha({
            "source": pin.get("source"),
            "package": pin.get("package"),
            "licence": pin.get("licence"),
            "model_sha256": pin.get("model_sha256"),
            "resource": pin.get("resource"),
        }) if pin_record_complete(pin) else ""
    body = {
        "strategy": "OpenEcg" if is_openecg(name) else name,
        "package_version": package,
        "model_sha256": model_sha,
        "pin_sha": pin_digest,
        **fields,
    }
    resolved = delineator_identity(body)
    if _PIN_OVERRIDE is None:
        _IDENTITY_CACHE[cache_key] = dict(resolved)
    return resolved


def require_verified(strategy: str) -> dict[str, str]:
    """Return the identity, or raise a typed refusal. An empty pin is unverified."""
    from delineation.errors import DelineatorUnavailable, DelineatorUnverified

    name = str(strategy or "").strip()
    if name == "ground_truth":
        name = "GroundTruthLudb"
    if not is_openecg(name):
        return current_identity(name)
    shown = "OpenEcg"
    try:
        from delineation.ort_import import import_onnxruntime

        import_onnxruntime()
    except ImportError as exc:
        raise DelineatorUnavailable(
            "onnxruntime is not installed; OpenECG is unavailable",
            strategy=shown,
        ) from exc
    try:
        import openecg  # noqa: F401
    except ImportError as exc:
        raise DelineatorUnavailable(
            "openecg is not installed; OpenECG is unavailable",
            strategy=shown,
        ) from exc
    pin = load_committed_pin()
    if not pin_record_complete(pin):
        raise DelineatorUnverified("OpenECG pin record is empty", strategy=shown)
    try:
        measured = measure_loaded_onnx()
    except Exception as exc:
        raise DelineatorUnavailable(
            f"OpenECG model bytes are not available: {exc}",
            strategy=shown,
        ) from exc
    mismatched = pin_field_mismatches(pin, measured)
    if mismatched:
        names = ", ".join(mismatched)
        raise DelineatorUnverified(
            f"OpenECG pin does not match the loaded model ({names})",
            strategy=shown,
        )
    return current_identity(shown)


def manifest_delineator(strategy: str) -> dict[str, Any]:
    """Block stored on a setup. OpenECG callers must already have passed ``require_verified``."""
    ident = current_identity(strategy)
    block: dict[str, Any] = {
        "strategy": ident["strategy"],
        "version": ident["strategy"],
        "package_version": ident.get("package_version", ""),
        "adapter_revision": ident.get("adapter_revision", ""),
        "model_checksum": ident.get("model_sha256", ""),
    }
    for name in (
        "model_sha256",
        "pin_sha",
        "cpu_class",
        "cpu_class_scheme",
        "onnxruntime_version",
        "graph_optimization_level",
        "thread_count",
        "neurokit2_version",
        "scipy_version",
        "numpy_version",
    ):
        if name in ident:
            block[name] = ident[name]
    if is_openecg(strategy):
        pin = load_committed_pin()
        block["provenance"] = {
            "source": str(pin.get("source") or ""),
            "package": str(pin.get("package") or ""),
            "licence": str(pin.get("licence") or ""),
            "model_sha256": str(pin.get("model_sha256") or "").lower(),
            "resource": str(pin.get("resource") or ""),
            "verified": pin_record_complete(pin),
            "cpu_class": ident.get("cpu_class", ""),
        }
    return block
