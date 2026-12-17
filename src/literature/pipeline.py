from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

from literature.build import (
    build_document_records,
    build_hierarchy,
    save_generated_documents,
    stamp_book_indexes,
)
from literature.sections import source_last_page
from literature.packages import (
    discover_packages,
    latest_version_dir,
    load_interface,
    next_version_dir,
)


SOURCE_NAMES = ("source.docx", "source.md")


@dataclass(frozen=True)
class BuildResult:
    package: str
    title: str
    version: str
    output_dir: Path
    n_lines: int
    n_documents: int
    n_book_documents: int
    files: dict[str, Path]


def build_version(version_dir: Path) -> BuildResult:
    """Parse source.docx (or source.md) in an existing Vn folder and write jsonl/indexes there."""
    interface = load_interface(version_dir)
    lines = list(interface.load_lines(version_dir))
    parse_bar = tqdm(lines, desc=f"{version_dir.parent.parent.name}/{version_dir.name}: parse", unit="line", leave=True)

    def on_line(raw_line: str) -> None:
        heading = interface.parse_heading(raw_line.strip())
        if heading is not None:
            parse_bar.set_postfix(section=heading[1][:48], refresh=False)

    try:
        book = build_hierarchy(interface, parse_bar, on_line=on_line)
    finally:
        parse_bar.close()

    # Sidecar written next to raw_source.docx by write_raw_from_original.
    page_objects_path = version_dir / "page_objects.json"
    last_page = source_last_page(version_dir)
    documents = build_document_records(
        book,
        include_empty=False,
        page_objects_path=page_objects_path,
        last_page=last_page,
    )
    book_documents = build_document_records(
        book,
        include_empty=True,
        page_objects_path=page_objects_path,
        last_page=last_page,
    )
    stamp_book_indexes(book)

    file_bar = tqdm(total=5, desc=f"{version_dir.name}: write", unit="file", leave=True)
    try:
        files = save_generated_documents(
            version_dir,
            book,
            documents,
            book_documents,
            on_file=lambda _name: file_bar.update(1),
        )
    finally:
        file_bar.close()

    return BuildResult(
        package=version_dir.parent.parent.name,
        title=str(interface.BOOK_TITLE),
        version=version_dir.name,
        output_dir=version_dir,
        n_lines=len(lines),
        n_documents=len(documents),
        n_book_documents=len(book_documents),
        files=files,
    )


def build_package(package_dir: Path) -> BuildResult:
    """Rebuild the latest version in place, or create V1 if none exist."""
    latest = latest_version_dir(package_dir)
    if latest is None or not any((latest / name).is_file() for name in SOURCE_NAMES):
        latest = next_version_dir(package_dir)
    return build_version(latest)


def build_all_documents(data_dir: Path | str | None = None) -> list[BuildResult]:
    """Rebuild the latest version of every literature package."""
    from ecgpipeline.paths import LITERATURE_ROOT

    data_path = Path(data_dir) if data_dir is not None else LITERATURE_ROOT
    packages = discover_packages(data_path)
    if not packages:
        raise FileNotFoundError(f"No document packages found under {data_path}")

    results: list[BuildResult] = []
    for package_dir in tqdm(packages, desc="Packages", unit="pkg"):
        results.append(build_package(package_dir))
    return results
