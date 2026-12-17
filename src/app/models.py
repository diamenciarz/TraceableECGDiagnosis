from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class GraphNode(BaseModel):
    id: str
    label: str
    type: str = "unknown"
    sources: list[str] = Field(default_factory=list)
    attrs: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    from_node: str = Field(alias="from")
    to_node: str = Field(alias="to")
    relation: str | None = None
    sources: list[str] = Field(default_factory=list)
    operator: str | None = None
    number: Any | None = None
    compare_to: Any | None = None
    qualifier: str | None = None
    attrs: dict[str, Any] = Field(default_factory=dict)


class GraphMeta(BaseModel):
    path: str
    node_count: int
    edge_count: int


class NodeHistoryEvent(BaseModel):
    event_id: str = ""
    op: str = ""
    node: str = ""
    tool: str = ""
    at: str = ""
    agent: str = ""
    thoughts: str = ""
    quotes: list[dict[str, Any]] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    from_visits: list[dict[str, str]] = Field(default_factory=list)


class GraphResponse(BaseModel):
    meta: GraphMeta
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    source_to_nodes: dict[str, list[str]]
    source_to_edges: dict[str, list[str]]
    node_history: list[NodeHistoryEvent] = Field(default_factory=list)


class SourcePayload(BaseModel):
    id: str
    title: str = "Source"
    heading_path: str = ""
    start_page: int | str | None = None
    page_content: str = ""
    html: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Original upload: markdown, pdf, text, or docx. Sections render as
    # Markdown only when this is markdown.
    original_format: str = "text"


class SourcesResponse(BaseModel):
    sources: dict[str, SourcePayload]


class BookIndexEntry(BaseModel):
    title: str
    index: int


class BookSectionMetadata(BaseModel):
    index: int
    heading_level: int = 1
    title: str
    start_page: int | str | None = None
    heading_path: str = ""
    chunk_type: str = ""
    source_id: str = ""
    file_name: str = ""
    version: str = ""
    virtual_path: str = ""


class AgentReasoningMessage(BaseModel):
    role: str
    content: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class BookSection(BaseModel):
    metadata: BookSectionMetadata
    page_content: str = ""
    agent_reasoning: list[AgentReasoningMessage] = Field(default_factory=list)


class BookCitationLocation(BaseModel):
    section_id: str
    title: str
    heading_path: str = ""
    index: int = 0
    file_name: str = ""
    version: str = ""


class BookReferenceIndex(BaseModel):
    articles: dict[str, BookCitationLocation] = Field(default_factory=dict)
    cited_from: dict[str, list[BookCitationLocation]] = Field(default_factory=dict)


class RunVersionCount(BaseModel):
    run: str
    node_count: int = 0
    edge_count: int = 0


class BookVersionOption(BaseModel):
    """One edition of a source in the Source Viewer version dropdown."""

    version: str
    node_count: int = 0
    edge_count: int = 0
    is_main: bool = False
    available: bool = True
    in_current_run: bool = True
    origin_run: str = ""
    runs: list[str] = Field(default_factory=list)
    ancestor_counts: list[RunVersionCount] = Field(default_factory=list)
    status: str = "cited"
    status_label: str = "cited"


class BookFile(BaseModel):
    file_name: str
    version: str
    virtual_path: str
    versions: list[str] = Field(default_factory=list)
    sections: list[BookSection] = Field(default_factory=list)
    sections_by_version: dict[str, list[BookSection]] = Field(default_factory=dict)
    references_by_version: dict[str, BookReferenceIndex] = Field(default_factory=dict)
    # Graph scope only: every edition the graph's fork chain selected or cited.
    version_options: list[BookVersionOption] = Field(default_factory=list)
    # Original upload of this literature package: markdown, pdf, text, or docx.
    original_format: str = "text"


class BookDiffRequest(BaseModel):
    file_name: str
    left_version: str
    right_version: str
    section_keys: list[str] = Field(default_factory=list)


class GraphSourceEntry(BaseModel):
    name: str
    versions: list[str] = Field(default_factory=list)
    primary_version: str = ""
    version_details: list[BookVersionOption] = Field(default_factory=list)


class BookResponse(BaseModel):
    documents_path: str
    index_path: str = ""
    sections: list[BookSection] = Field(default_factory=list)
    section_index: list[BookIndexEntry] = Field(default_factory=list)
    documents: list[BookFile] = Field(default_factory=list)
    # "all": every source in the corpus. "graph": only the sources and
    # editions the loaded graph was built from (Source Viewer).
    scope: str = "all"
    graph_loaded: bool | None = None
    graph_sources: list[GraphSourceEntry] = Field(default_factory=list)
    graph_sources_basis: list[str] = Field(default_factory=list)
    # "name/version" pairs the graph used that are no longer on disk.
    missing_sources: list[str] = Field(default_factory=list)


class SignalCatalogRecord(BaseModel):
    name: str
    dataset: str
    source_kind: str
    signal_id: str | None = None
    selectable: bool
    label: str
    relative_path: str
    corrupt_reason: str | None = None
    has_cache: bool = False
    has_context: bool = False


class SignalCatalogDataset(BaseModel):
    name: str
    records: list[SignalCatalogRecord] = Field(default_factory=list)


class SignalCatalogRoot(BaseModel):
    kind: str
    datasets: list[SignalCatalogDataset] = Field(default_factory=list)


class SignalSummary(BaseModel):
    signal_id: str
    source_kind: str
    label: str
    relative_path: str
    dataset: str | None = None
    name: str | None = None
    has_context: bool = False
    n_samples: int | None = None
    duration_seconds: float | None = None
    patient_id: str | None = None
    patient_name: str | None = None


class PatientNameRequest(BaseModel):
    name: str = ""


class PatientDocumentTextRequest(BaseModel):
    link: str
    text: str


class SignalContextTextRequest(BaseModel):
    text: str = ""


class PatientDocumentLinkRequest(BaseModel):
    link: str


class PatientDocumentNameRequest(BaseModel):
    link: str
    name: str = ""


class SignalListResponse(BaseModel):
    signals: list[SignalSummary]
    roots: list[SignalCatalogRoot] = Field(default_factory=list)
    default_signal_id: str | None = None


class SignalWindowPayload(BaseModel):
    start_sample: int
    end_sample: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    n_samples: int


class SignalDataPayload(BaseModel):
    signal_id: str
    source_kind: str
    label: str
    sampling_rate: int
    lead_order: list[str]
    data: dict[str, list[float]]
    heartbeat_boundaries: list[int] | None = None
    window: SignalWindowPayload | None = None
    cached_ranges: list[dict[str, int]] | None = None


class SignalEvaluationRequest(BaseModel):
    graph_path: str
    signal_id: str
    delineation_strategy: str | None = None
    window_start_sample: int | None = None
    window_end_sample: int | None = None
    reasoning_agent: bool = False
    patient_values: dict[str, str | int | float | bool] | None = None
    accept_session: bool = False


def _usd_amount(value: float | None) -> float | None:
    """Finite USD amount of 0 or more. Empty stays empty."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("cost limit must be a USD amount of 0 or more")
    number = float(value)
    if number < 0 or number != number or number in {float("inf"), float("-inf")}:
        raise ValueError("cost limit must be a USD amount of 0 or more")
    return number


class PatientAssignmentRequest(BaseModel):
    graph_path: str
    patient_id: str
    signal_id: str
    cost_limit_usd: float | None = None

    @field_validator("cost_limit_usd", mode="before")
    @classmethod
    def _cost_limit(cls, value: float | None) -> float | None:
        return _usd_amount(value)


class PatientAssignmentRow(BaseModel):
    node_name: str
    label: str = ""
    datatype: str = "string"
    subject_key: str = ""
    description: str = ""
    value: str | int | float | bool | None = None
    quotes: list[str] = []
    spans: list[dict[str, int | str]] = []


class PatientAssignmentCacheRequest(PatientAssignmentRequest):
    assignments: list[PatientAssignmentRow] = []


class SignalReasonAppliedRequest(BaseModel):
    graph_path: str
    signal_id: str
    applied: str
    delineation_strategy: str | None = None


class SignalDelineateRequest(BaseModel):
    signal_id: str
    delineation_strategy: str | None = None
    window_start_sample: int | None = None
    window_end_sample: int | None = None


class CaseSessionRequest(BaseModel):
    patient_id: str
    signal_id: str
    graph_path: str
    delineation_strategy: str | None = None
    window_start_sample: int | None = None
    window_end_sample: int | None = None
    patient_values: dict[str, str | int | float | bool] | None = None


class CaseSessionRunRequest(BaseModel):
    """Optional reasoning agent for POST /api/case-sessions/{id}/run (STA-349)."""

    agent: str | None = None
    cost_limit_usd: float | None = None

    @field_validator("cost_limit_usd", mode="before")
    @classmethod
    def _positive_cost_limit(cls, value: float | None) -> float | None:
        return _usd_amount(value)


class LiveReplayRequest(BaseModel):
    record: str
    speed: float = 1.0
    chunk_seconds: float = 2.0
    window_seconds: float = 10.0
    reasoning_interval_seconds: float = 10.0
    token_cap: int | None = None
    plot_mode: str = "scroll"
    graph_path: str | None = None
    delineation_strategy: str | None = None
    patient_id: str = ""
    reasoning_auto: bool = True
    plot_interval_seconds: float | None = None


class LiveDeviceRequest(BaseModel):
    fs: int
    channels: list[str]
    chunk_seconds: float = 2.0
    window_seconds: float = 10.0
    reasoning_interval_seconds: float = 10.0
    token_cap: int | None = None
    plot_mode: str = "scroll"
    graph_path: str | None = None
    delineation_strategy: str | None = None
    patient_id: str = ""
    reasoning_auto: bool = True
    plot_interval_seconds: float | None = None


class LiveReasoningAutoRequest(BaseModel):
    enabled: bool


class LiveRunRequest(BaseModel):
    """Optional body of POST /api/live/{id}/run. Omitted budget means the 2.0 USD UI default."""

    cost_limit_usd: float | None = None

    @field_validator("cost_limit_usd", mode="before")
    @classmethod
    def _cost_limit(cls, value: float | None) -> float | None:
        return _usd_amount(value)


class LiveChunkRequest(BaseModel):
    data: dict[str, list[float]] | None = None
    samples: list[list[float]] | None = None


class EvaluationCell(BaseModel):
    signal_id: str
    step: str
    force: bool = False
    fresh_patient_values: bool = False


class EvaluationRunRequest(BaseModel):
    cells: list[EvaluationCell] | None = None
    tests: list[str] = []
    kb: str = ""
    setup_id: str | None = None
    splits: dict[str, str | None] | None = None
    delineator: str | None = None
    reasoning: bool = False
    cost_limit_usd: float | None = None
    agent_name: str | None = None
    rerun_of: str | None = None

    @field_validator("cost_limit_usd", mode="before")
    @classmethod
    def _cost_limit(cls, value: float | None) -> float | None:
        return _usd_amount(value)


class MappingReviewPicksBody(BaseModel):
    """Node picks for a mapping review. Used by the Wiki case session and the evaluation host."""

    picks: list[dict[str, Any]] | None = Field(default=None)


class EvaluationSetupAccept(BaseModel):
    agents: dict[str, dict[str, str]] = Field(default_factory=dict)
    delineator: str | None = None
    reasoning: bool | None = None
    preclose_enabled: bool | None = None
    dataset_namespace: str = ""
    cohort_record_ids: list[str] = Field(default_factory=list)
    execution_profile: str = "standard"
    split_id: str | None = None
    split_fingerprint: str | None = None


class EvaluationCompareArmsRequest(BaseModel):
    setup_ids: list[str] = Field(default_factory=list)
    out_dir: str


class EvaluationCompareKbRequest(BaseModel):
    left: str
    right: str
    out_dir: str


class SplitProposeRequest(BaseModel):
    column: str
    held_out_values: list[str] = Field(default_factory=list)


class SplitSaveRequest(BaseModel):
    tune: list[str]
    held_out: list[str]
    made_from: dict[str, Any] | None = None
    note: str = ""


class SplitResolveRequest(BaseModel):
    splits: dict[str, str | None] = Field(default_factory=dict)


class ActiveKbUpdate(BaseModel):
    path: str


class UiPreferencesUpdate(BaseModel):
    graph_pane_height_ratio: float | None = None
    left_pane_width_ratio: float | None = None
    right_pane_width_ratio: float | None = None
    search_results_height_ratio: float | None = None
    search_results_open_height_ratio: float | None = None
    reasoning_agent: bool | None = None
    case_session_reasoning_agent: str | None = None
    case_session_reasoning_agent_chosen: bool | None = None
    last_graph_path: str | None = None
    last_signal_id: str | None = None
    last_delineation_strategy: str | None = None
    delineation_pref_epoch: str | None = None
    extractor_left_ratio: float | None = None
    extractor_pdf_ratio: float | None = None
    extractor_raw_ratio: float | None = None
    extractor_prompt_ratio: float | None = None
    extractor_chat_ratio: float | None = None
    extractor_selected_source: str | None = None
    extractor_selected_versions: dict[str, str] | None = None
    builder_left_ratio: float | None = None
    builder_right_ratio: float | None = None
    builder_compare_left_ratio: float | None = None
    builder_compare_right_ratio: float | None = None
    builder_source_ratio: float | None = None
    builder_source_list_ratio: float | None = None
    builder_source_notes_ratio: float | None = None
    builder_selected_source: str | None = None
    builder_selected_versions: dict[str, str] | None = None
    builder_enabled_sources: list[str] | None = None
    builder_user_prompt: str | None = None
    builder_source_notes: dict[str, dict[str, str]] | None = None
    patient_list_ratio: float | None = None
    patient_docs_ratio: float | None = None
    diagnose_picks_ratio: float | None = None
    diagnose_kb_ratio: float | None = None
    diagnose_ontology_ratio: float | None = None
    diagnose_signal_ratio: float | None = None
    diagnose_graph_path: str | None = None
    diagnose_patient_id: str | None = None
    diagnose_signal_id: str | None = None
    builder_context_tokens: int | None = None
    reasoning_context_tokens: int | None = None
    evaluation_splits: dict[str, str | None] | None = None
    wiki_dock_layouts: dict[str, dict[str, object]] | None = None
    wiki_dock_default_layout: dict[str, object] | None = None

    @model_validator(mode="after")
    def _legacy_diagnose_kb_ratio(self) -> "UiPreferencesUpdate":
        if self.diagnose_kb_ratio is None and self.diagnose_ontology_ratio is not None:
            self.diagnose_kb_ratio = self.diagnose_ontology_ratio
        return self

    @field_validator("builder_context_tokens", "reasoning_context_tokens", mode="before")
    @classmethod
    def _context_tokens(cls, value: Any) -> int | None:
        """Positive token count. Missing and invalid values are the full window (None).

        A value above the selected model's window is stored and clamped when the
        run reads it. This validator does not know that window.
        """
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text.isdigit():
                return None
            number = int(text)
        elif isinstance(value, float):
            if not value.is_integer():
                return None
            number = int(value)
        elif isinstance(value, int):
            number = value
        else:
            return None
        if number < 1:
            return None
        return number


class SignalEvaluationResponse(BaseModel):
    graph_path: str
    signal: dict[str, Any]
    rules: dict[str, Any]
