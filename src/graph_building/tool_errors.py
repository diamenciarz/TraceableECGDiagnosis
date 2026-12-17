"""The one validation-error format of the builder worker and lead tools.

``Error: field "<name>": <what is wrong>. Allowed: <values>.``

A message that already has that shape (an inner error passed up through a wrapping layer as
``why``) is folded in, not wrapped again: the result still has exactly one ``Error:`` and one
``Allowed:``. The inner ``Allowed:`` wins over the wrapper's.
"""

from __future__ import annotations

import re

_ALLOWED = re.compile(r"\.?\s*Allowed:\s*(?P<values>.*)$", re.DOTALL)
_ERROR_PREFIX = re.compile(r"^\s*(?:Error:\s*)+")


def tool_error(field: str, why: str, allowed: str = "") -> str:
    """One error line that names the failing field. Never stacks ``Error:`` or ``Allowed:``."""
    name = _ERROR_PREFIX.sub("", str(field or "")).strip()
    detail = _ERROR_PREFIX.sub("", str(why or "")).strip()
    values = str(allowed or "").strip().rstrip(".")
    found = _ALLOWED.search(detail)
    if found:
        inner = found.group("values").strip().rstrip(".")
        detail = detail[: found.start()]
        values = inner or values
    detail = detail.strip().rstrip(".")
    return f'Error: field "{name}": {detail}. Allowed: {values}.'
