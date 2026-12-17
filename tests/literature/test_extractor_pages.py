from pathlib import Path
from types import SimpleNamespace

import pytest

from literature.extractor.agent import (
    AgentFileUpdate,
    ExtractionAborted,
    ExtractorMemory,
    ExtractorState,
    HeadingCandidate,
    OutlineEntry,
    PageTransform,
    PlanPageResult,
    SkeletonRequired,
    apply_agent_updates,
    apply_page_state,
    compose_source_pages,
    fallback_consolidate,
    load_memory,
    normalize_citations,
    page_lines,
    parse_skeleton_lines,
    run_extraction,
    run_table_of_contents,
    save_memory,
    skill_rel,
    split_source_pages,
)
from literature.extractor.docx_io import paragraphs, raw_source_has_text, write_docx
from literature.extractor.runs import RawSourceRequired, TocRequired, start_extraction_run
from literature.extractor.store import load_extraction_prompt


def test_skill_rel_normalizes_names():
    assert skill_rel("skip") == "skills/skip.md"
    assert skill_rel("skills/tables.md") == "skills/tables.md"
    assert skill_rel("../x.md") == "skills/x.md"


def test_apply_agent_updates_keeps_only_known_paths():
    allowed = {"README.md": "a", "skills/skip.md": "b"}
    updates, deletions = apply_agent_updates(
        allowed,
        [
            AgentFileUpdate(path="skills/tables.md", content="turn tables into bullets"),
            AgentFileUpdate(path="skills/skip.md", content="", delete=True),
            AgentFileUpdate(path="../secret.md", content="nope"),
            AgentFileUpdate(path="root.txt", content="nope"),
        ],
    )
    assert updates == {"skills/tables.md": "turn tables into bullets"}
    assert deletions == ["skills/skip.md"]


def test_normalize_citations_expands_ranges():
    assert normalize_citations("see ref. [99, 104] and [6–8].") == "see \\cite{99,104} and \\cite{6,7,8}."


def test_skip_state_carries_until_new_section():
    state = ExtractorState(skip_until_new_section=True, skip_reason="acknowledgements", heading_stack=["Acknowledgements"])
    skipped = PageTransform(body="", skip_until_new_section=True, skip_reason="acknowledgements", heading_stack=["Acknowledgements"])
    state = apply_page_state(state, skipped)
    assert state.skip_until_new_section is True
    assert page_lines(4, skipped) == ["===== PAGE 4 ====="]

    resumed = PageTransform(
        body="## Introduction\nClinical definition of MI.",
        skip_until_new_section=False,
        heading_stack=["Introduction"],
    )
    state = apply_page_state(state, resumed)
    assert state.skip_until_new_section is False
    assert "Introduction" in "\n".join(page_lines(5, resumed))


def _demo_raw(version: Path) -> None:
    write_docx(
        version / "raw_source.docx",
        "\n".join(
            [
                "===== PAGE 1 =====",
                "Acknowledgements",
                "The authors thank everyone.",
                "===== PAGE 2 =====",
                "still acknowledgements",
                "===== PAGE 3 =====",
                "Introduction",
                "Clinical definition of MI.",
            ]
        ),
    )


def test_parse_skeleton_reads_user_hashes():
    entries = parse_skeleton_lines(
        [
            "===== PAGE 1 =====",
            "# Title",
            "===== PAGE 3 =====",
            "### Introduction",
        ]
    )
    assert [(item.page, item.level, item.title) for item in entries] == [
        (1, 1, "Title"),
        (3, 3, "Introduction"),
    ]


def test_table_of_contents_writes_skeleton_not_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    _demo_raw(version)
    monkeypatch.setattr(
        "literature.extractor.agent.build_version",
        lambda version_dir: SimpleNamespace(version=version_dir.name, n_documents=1, output_dir=version_dir),
    )
    monkeypatch.setattr("literature.extractor.agent.write_interface_py", lambda *_args, **_kwargs: None)

    def plan(*, page_number: int, raw: str, instructions: str, state: ExtractorState, memory: ExtractorMemory) -> PlanPageResult:
        if "Introduction" in raw:
            return PlanPageResult(
                candidates=[HeadingCandidate(title="Introduction", role_guess="section")],
                notes=["Keep cite numbers"],
                pin_notes=True,
                heading_stack=["Introduction"],
            )
        return PlanPageResult(
            candidates=[HeadingCandidate(title="Acknowledgements", role_guess="front_matter")],
            skip_until_new_section=True,
            skip_reason="acknowledgements",
            heading_stack=["Acknowledgements"],
        )

    events: list[dict] = []
    run_table_of_contents(
        package_dir=package,
        version_dir=version,
        instructions="plan headings",
        plan_page=plan,
        consolidate=lambda **kwargs: fallback_consolidate(kwargs["candidates"], kwargs["notes"]),
        on_event=events.append,
    )
    lines = paragraphs(version / "source.docx")
    text = "\n".join(lines)
    assert lines.count("===== PAGE 1 =====") == 1
    assert lines.count("===== PAGE 3 =====") == 1
    assert "## Introduction" in text
    assert "Acknowledgements" not in text
    assert "The authors thank everyone" not in text
    assert "Clinical definition of MI." not in text
    memory = load_memory(version)
    assert any("cite" in note.text.lower() for note in memory.notes)
    assert any(event.get("phase") == "plan" for event in events)


def test_extraction_uses_edited_skeleton_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    _demo_raw(version)
    write_docx(
        version / "source.docx",
        "\n".join(
            [
                "===== PAGE 1 =====",
                "===== PAGE 2 =====",
                "===== PAGE 3 =====",
                "### Introduction",
            ]
        ),
    )
    monkeypatch.setattr(
        "literature.extractor.agent.build_version",
        lambda version_dir: SimpleNamespace(version=version_dir.name, n_documents=1, output_dir=version_dir),
    )
    monkeypatch.setattr(
        "literature.extractor.agent.append_cost",
        lambda *_args, **_kwargs: {"usd": 0, "usd_cumulative": 0},
    )
    monkeypatch.setattr("literature.extractor.agent.write_interface_py", lambda *_args, **_kwargs: None)

    seen_notes: list[str] = []

    def transform(
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PageTransform:
        seen_notes.extend(note.text for note in memory.notes)
        match = next((item for item in memory.outline if item.page == page_number), None)
        extra = ["page note"] if page_number == 1 else []
        if match:
            return PageTransform(
                body=f"{'#' * match.level} {match.title}\nClinical definition of MI.",
                heading_stack=[match.title],
                notes=extra,
            )
        return PageTransform(body="", skip_until_new_section=True, skip_reason="empty", notes=extra)

    run_extraction(
        package_dir=package,
        version_dir=version,
        instructions="copy, do not paraphrase",
        transform_page=transform,
    )
    text = "\n".join(paragraphs(version / "source.docx"))
    assert "### Introduction" in text
    assert not any(line.startswith("## Introduction") for line in text.splitlines())
    assert "Clinical definition of MI." in text
    assert "page note" in seen_notes


def test_page_loop_writes_markers_and_copies_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    (package / "original.txt").write_text("ignored", encoding="utf-8")
    _demo_raw(version)
    write_docx(
        version / "source.docx",
        "\n".join(
            [
                "===== PAGE 1 =====",
                "===== PAGE 2 =====",
                "===== PAGE 3 =====",
                "## Introduction",
            ]
        ),
    )
    monkeypatch.setattr(
        "literature.extractor.agent.build_version",
        lambda version_dir: SimpleNamespace(version=version_dir.name, n_documents=1, output_dir=version_dir),
    )
    monkeypatch.setattr(
        "literature.extractor.agent.append_cost",
        lambda *_args, **_kwargs: {"usd": 0, "usd_cumulative": 0},
    )
    monkeypatch.setattr("literature.extractor.agent.write_interface_py", lambda *_args, **_kwargs: None)

    def transform(
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PageTransform:
        if "Introduction" in raw:
            return PageTransform(
                body="## Introduction\nClinical definition of MI.",
                skip_until_new_section=False,
                heading_stack=["Introduction"],
            )
        return PageTransform(
            body="",
            skip_until_new_section=True,
            skip_reason="acknowledgements",
            heading_stack=["Acknowledgements"],
        )

    run_extraction(
        package_dir=package,
        version_dir=version,
        instructions="copy, do not paraphrase",
        transform_page=transform,
    )
    lines = paragraphs(version / "source.docx")
    assert lines.count("===== PAGE 1 =====") == 1
    assert lines.count("===== PAGE 2 =====") == 1
    assert lines.count("===== PAGE 3 =====") == 1
    text = "\n".join(lines)
    assert "The authors thank everyone" not in text
    assert "Clinical definition of MI." in text


def test_start_requires_raw_source(tmp_path: Path):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    with pytest.raises(RawSourceRequired, match="raw_source.docx is missing"):
        start_extraction_run(package, "V1")
    write_docx(version / "raw_source.docx", "===== PAGE 1 =====\n")
    assert raw_source_has_text(version / "raw_source.docx") is False
    with pytest.raises(RawSourceRequired, match="missing or empty"):
        start_extraction_run(package, "V1", mode="toc")


def test_extract_requires_skeleton(tmp_path: Path):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    write_docx(version / "raw_source.docx", "===== PAGE 1 =====\nHello")
    write_docx(version / "source.docx", "===== PAGE 1 =====\nplain text only")
    with pytest.raises(SkeletonRequired, match="no section headings"):
        run_extraction(package_dir=package, version_dir=version, instructions="x")
    with pytest.raises(TocRequired, match="no section headings"):
        start_extraction_run(package, "V1", mode="extract")


def test_split_and_compose_keep_unwritten_pages():
    remainder = split_source_pages(
        [
            "===== PAGE 1 =====",
            "===== PAGE 2 =====",
            "## Introduction",
        ]
    )
    written = {1: ["===== PAGE 1 ====="]}
    lines = compose_source_pages(2, written, remainder)
    assert lines == ["===== PAGE 1 =====", "===== PAGE 2 =====", "## Introduction"]


def _patch_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "literature.extractor.agent.build_version",
        lambda version_dir: SimpleNamespace(version=version_dir.name, n_documents=1, output_dir=version_dir),
    )
    monkeypatch.setattr(
        "literature.extractor.agent.append_cost",
        lambda *_args, **_kwargs: {"usd": 0, "usd_cumulative": 0},
    )
    monkeypatch.setattr("literature.extractor.agent.write_interface_py", lambda *_args, **_kwargs: None)


def test_stop_mid_extract_keeps_written_pages_and_remaining_headings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    _demo_raw(version)
    write_docx(
        version / "source.docx",
        "\n".join(
            [
                "===== PAGE 1 =====",
                "===== PAGE 2 =====",
                "===== PAGE 3 =====",
                "## Introduction",
            ]
        ),
    )
    _patch_extract(monkeypatch)
    seen: list[int] = []

    def transform(
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PageTransform:
        seen.append(page_number)
        if "Introduction" in raw:
            return PageTransform(
                body="## Introduction\nClinical definition of MI.",
                heading_stack=["Introduction"],
            )
        return PageTransform(body="", skip_until_new_section=True, skip_reason="acknowledgements")

    with pytest.raises(ExtractionAborted):
        run_extraction(
            package_dir=package,
            version_dir=version,
            instructions="copy",
            transform_page=transform,
            cancelled=lambda: len(seen) >= 1,
        )
    text = "\n".join(paragraphs(version / "source.docx"))
    assert "===== PAGE 1 =====" in text
    assert "## Introduction" in text
    assert "Clinical definition of MI." not in text
    assert load_memory(version).last_written_page == 1
    assert seen == [1]

    seen.clear()
    run_extraction(
        package_dir=package,
        version_dir=version,
        instructions="copy",
        transform_page=transform,
    )
    assert seen == [2, 3]
    finished = "\n".join(paragraphs(version / "source.docx"))
    assert "## Introduction" in finished
    assert "Clinical definition of MI." in finished


def test_stop_before_first_page_leaves_skeleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    _demo_raw(version)
    skeleton = "\n".join(
        [
            "===== PAGE 1 =====",
            "===== PAGE 2 =====",
            "===== PAGE 3 =====",
            "## Introduction",
        ]
    )
    write_docx(version / "source.docx", skeleton)
    _patch_extract(monkeypatch)
    with pytest.raises(ExtractionAborted):
        run_extraction(
            package_dir=package,
            version_dir=version,
            instructions="copy",
            transform_page=lambda **_kwargs: PageTransform(body="should not run"),
            cancelled=lambda: True,
        )
    assert "\n".join(paragraphs(version / "source.docx")) == skeleton


def test_extract_recovers_outline_from_memory_if_source_was_emptied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    _demo_raw(version)
    write_docx(version / "source.docx", "===== PAGE 1 =====")
    save_memory(
        version,
        ExtractorMemory(
            outline=[
                OutlineEntry(title="Introduction", level=2, page=3, include=True),
            ]
        ),
    )
    _patch_extract(monkeypatch)

    def transform(
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PageTransform:
        match = next((item for item in memory.outline if item.page == page_number), None)
        if match:
            return PageTransform(body=f"{'#' * match.level} {match.title}\nbody", heading_stack=[match.title])
        return PageTransform(body="")

    run_extraction(package_dir=package, version_dir=version, instructions="copy", transform_page=transform)
    text = "\n".join(paragraphs(version / "source.docx"))
    assert "## Introduction" in text
    assert "body" in text


def test_plan_prompt_omits_transcribe_and_table_skills(tmp_path: Path):
    package = tmp_path / "Demo"
    version = package / "generated_documents" / "V1"
    version.mkdir(parents=True)
    agents = version / "agents"
    (agents / "prompts").mkdir(parents=True)
    (agents / "skills").mkdir(parents=True)
    (agents / "README.md").write_text("mission", encoding="utf-8")
    (agents / "prompts" / "plan.md").write_text("PLAN_ONLY", encoding="utf-8")
    (agents / "prompts" / "transcribe.md").write_text("TRANSCRIBE_ONLY", encoding="utf-8")
    (agents / "skills" / "skip.md").write_text("SKIP", encoding="utf-8")
    (agents / "skills" / "tables.md").write_text("TABLES", encoding="utf-8")
    plan = load_extraction_prompt(package, "V1", "plan")
    transcribe = load_extraction_prompt(package, "V1", "transcribe")
    assert "PLAN_ONLY" in plan
    assert "TRANSCRIBE_ONLY" not in plan
    assert "TABLES" not in plan
    assert "SKIP" in plan
    assert "TRANSCRIBE_ONLY" in transcribe
    assert "PLAN_ONLY" not in transcribe
    assert "TABLES" in transcribe
