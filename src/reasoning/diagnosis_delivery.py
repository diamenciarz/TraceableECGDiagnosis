"""Per-diagnosis delivery map for the lead's ``inspect_diagnosis`` (case B item 7).

The lead re-requested the same diagnoses with different id subsets, so the whole
batch was never byte-identical and the body-level pointer never fired. This map
works per diagnosis id instead:

* ``content_hash`` is the SHA-256 of the canonical JSON of the diagnosis row
  (id, rules, qualifiers, missing_patient, math_status, scope, ...). A row is
  unchanged iff its hash equals the hash last delivered for that id.
* The tool owns the map. It keeps the last delivered full row per id and the
  qualifier definitions already delivered, in memory and in one JSON file in
  the run directory, so it does not depend on the conversation window. A
  context clear or trim cannot make a pointer dangle: ``inspect_diagnosis_detail``
  answers from the map (or computes the row live), never from old messages.
* Shared qualifier definitions (text, targets, effect, condition) go out once
  per qualifier id; later rows carry only applies / reason / source and name the
  diagnosis that delivered the definition.

There is no size or token cap here. Every fact is delivered in full at least
once; only a repeat of an unchanged fact is replaced.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text

DELIVERY_FILENAME = "diagnosis_delivery.json"
DEFINITION_FIELDS = ("text", "targets", "effect", "condition")
DETAIL_TOOL = "inspect_diagnosis_detail"
HASH_KEY = "content_hash"


def canonical_json(row: Any) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


def content_hash(row: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a diagnosis row (without its own hash key)."""
    body = {key: value for key, value in row.items() if key != HASH_KEY}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


class DiagnosisDelivery:
    """What one consumer (the lead) was already sent, per diagnosis id."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._rows: dict[str, dict[str, Any]] = {}
        self._definitions: dict[str, dict[str, Any]] = {}
        self._load()

    @classmethod
    def for_run_dir(cls, run_dir: Path | str) -> DiagnosisDelivery:
        return cls(Path(run_dir) / DELIVERY_FILENAME)

    # -- durable map -------------------------------------------------------------

    def stored(self, diagnosis_id: str) -> dict[str, Any] | None:
        """``{"content_hash", "row"}`` last delivered for ``diagnosis_id``."""
        with self._lock:
            entry = self._rows.get(str(diagnosis_id))
            return json.loads(canonical_json(entry)) if entry else None

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            rows = data.get("rows")
            defs = data.get("qualifier_definitions")
            self._rows = rows if isinstance(rows, dict) else {}
            self._definitions = defs if isinstance(defs, dict) else {}

    def _save(self) -> None:
        if self.path is None:
            return
        payload = {"rows": self._rows, "qualifier_definitions": self._definitions}
        try:
            replace_text(self.path, canonical_json(payload))
        except OSError:
            pass

    # -- delivery ----------------------------------------------------------------

    def deliver(self, diagnosis_id: str, row: dict[str, Any]) -> dict[str, Any]:
        """The item the lead receives for ``row``: full row, delta, or pointer."""
        ident = str(diagnosis_id)
        row = {"diagnosis": ident, **row}
        digest = content_hash(row)
        with self._lock:
            prior = self._rows.get(ident)
            if prior and prior.get(HASH_KEY) == digest:
                item = {
                    "diagnosis": ident,
                    HASH_KEY: digest,
                    "unchanged": (
                        "delivered earlier and not changed since; the full row is "
                        f"{DETAIL_TOOL}(diagnosis={ident!r})"
                    ),
                }
            elif prior:
                changed = {
                    key: value
                    for key, value in row.items()
                    if key not in prior["row"] or canonical_json(prior["row"][key]) != canonical_json(value)
                }
                removed = sorted(key for key in prior["row"] if key not in row)
                if "qualifiers" in changed:
                    changed["qualifiers"] = self._without_known_definitions(
                        ident, changed["qualifiers"]
                    )
                item = {
                    "diagnosis": ident,
                    HASH_KEY: digest,
                    "changed_since": prior.get(HASH_KEY),
                    "delta": changed,
                }
                if removed:
                    item["removed"] = removed
            else:
                item = dict(row)
                if "qualifiers" in item:
                    item["qualifiers"] = self._without_known_definitions(ident, item["qualifiers"])
                item[HASH_KEY] = digest
            self._rows[ident] = {HASH_KEY: digest, "row": json.loads(canonical_json(row))}
            self._save()
            return item

    def full_row(self, diagnosis_id: str, row: dict[str, Any]) -> dict[str, Any]:
        """The full current row (definitions inline). Records it as delivered in full."""
        ident = str(diagnosis_id)
        row = {"diagnosis": ident, **row}
        digest = content_hash(row)
        with self._lock:
            self._rows[ident] = {HASH_KEY: digest, "row": json.loads(canonical_json(row))}
            for item in row.get("qualifiers") or []:
                if isinstance(item, dict) and item.get("id"):
                    self._definitions[str(item["id"])] = {
                        "hash": _definition_hash(item),
                        "delivered_in": ident,
                    }
            self._save()
        full = dict(row)
        full[HASH_KEY] = digest
        return full

    def _without_known_definitions(self, ident: str, qualifiers: Any) -> Any:
        if not isinstance(qualifiers, list):
            return qualifiers
        out: list[Any] = []
        for item in qualifiers:
            if not isinstance(item, dict) or not item.get("id"):
                out.append(item)
                continue
            qid = str(item["id"])
            digest = _definition_hash(item)
            known = self._definitions.get(qid)
            if known and known.get("hash") == digest:
                slim = {key: value for key, value in item.items() if key not in DEFINITION_FIELDS}
                slim["definition_delivered_in"] = known.get("delivered_in")
                out.append(slim)
                continue
            self._definitions[qid] = {"hash": digest, "delivered_in": ident}
            out.append(item)
        return out


def _definition_hash(item: dict[str, Any]) -> str:
    body = {key: item.get(key) for key in DEFINITION_FIELDS if key in item}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
