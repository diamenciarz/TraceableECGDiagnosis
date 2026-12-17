"""Run records shared by KB builds and evaluations.

The module does not depend on a builder implementation. Callers pass agent ids
and role strings. Nothing here reads or writes API keys or environment values.
"""

from run_records.context import AgentContext, bound_agent, current_agent
from run_records.gitinfo import git_snapshot
from run_records.hooks import (
    ProgressHooks,
    get_progress_hooks,
    notify,
    notify_cost,
    notify_log,
    notify_manifest,
    notify_progress,
    notify_status,
    set_progress_hooks,
)
from run_records.log import (
    log_history_skipped,
    log_relation_decision,
    log_revisit,
    log_section_visit,
    log_tool_call,
    read_run_log,
)
from run_records.manifest import (
    add_conflict_without_new_source,
    finalize_manifest,
    load_manifest,
    start_manifest,
    update_manifest,
)
from run_records.names import (
    MANIFEST_FILENAME,
    PROVENANCE_FILENAME,
    RUN_LOG_FILENAME,
    SEARCH_LOG_FILENAME,
)
from run_records.provenance import add_provenance, load_provenance
from run_records.redact import redact
from run_records.search import log_search, read_search_log

__all__ = [
    "MANIFEST_FILENAME",
    "PROVENANCE_FILENAME",
    "RUN_LOG_FILENAME",
    "SEARCH_LOG_FILENAME",
    "AgentContext",
    "ProgressHooks",
    "add_conflict_without_new_source",
    "add_provenance",
    "bound_agent",
    "current_agent",
    "finalize_manifest",
    "get_progress_hooks",
    "git_snapshot",
    "load_manifest",
    "load_provenance",
    "log_history_skipped",
    "log_relation_decision",
    "log_revisit",
    "log_search",
    "log_section_visit",
    "log_tool_call",
    "notify",
    "notify_cost",
    "notify_log",
    "notify_manifest",
    "notify_progress",
    "notify_status",
    "read_run_log",
    "read_search_log",
    "redact",
    "set_progress_hooks",
    "start_manifest",
    "update_manifest",
]
