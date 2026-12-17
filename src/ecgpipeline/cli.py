"""Thin CLI for the four ECGPipeline phases. Notebooks remain the detailed UI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _repo_cwd() -> None:
    from ecgpipeline.paths import ensure_repo_cwd

    ensure_repo_cwd()


def _graphml_path(value: str) -> Path:
    from ecgpipeline.paths import RUNS_DIR

    raw = Path(value)
    if raw.suffix.lower() == ".graphml" and raw.is_file():
        return raw.resolve()
    name = value.strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    candidate = RUNS_DIR / name / "Graph.graphml"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"No Graph.graphml for {value!r}. Pass a run folder under {RUNS_DIR} or a .graphml path."
    )


def cmd_documents_build(_args: argparse.Namespace) -> int:
    _repo_cwd()
    from ecgpipeline.paths import LITERATURE_ROOT
    from literature.pipeline import build_all_documents

    results = build_all_documents(LITERATURE_ROOT)
    for item in results:
        print(f"{item.package}: {item.version} ({item.n_documents} documents) -> {item.output_dir}")
    return 0


def _literature_package(value: str) -> Path:
    raw = Path(value)
    if raw.is_dir():
        return raw.resolve()
    from ecgpipeline.paths import LITERATURE_ROOT

    candidate = LITERATURE_ROOT / value
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(f"No literature package {value!r}")


def cmd_documents_ingest_scans(args: argparse.Namespace) -> int:
    """Send pages with no text layer through the vision model. Opt-in."""
    _repo_cwd()
    from literature.scanned import ingest_scanned_pages

    package = _literature_package(args.package)
    llm = None
    if not args.dry_run:
        from literature.extractor.page_media import vision_llm

        llm = vision_llm()
    result = ingest_scanned_pages(
        package,
        vision=not args.dry_run,
        llm=llm,
        version=args.version,
        min_chars=args.min_chars,
        run_dir=Path(args.run_dir) if args.run_dir else None,
    )
    listed = ", ".join(str(page) for page in result.pages) or "(none)"
    if args.dry_run:
        print(
            f"{result.package}/{result.version}: {len(result.pages)} pages would be sent "
            f"(near-empty text layer, min_chars={args.min_chars}): {listed}"
        )
        return 0
    print(
        f"{result.package}/{result.version}: sent {result.called} pages -> {result.sections_path}"
    )
    print(f"pages: {listed}")
    if result.run_dir is not None:
        print(f"run records: {result.run_dir}")
    return 0


def cmd_agents_run(args: argparse.Namespace) -> int:
    _repo_cwd()
    if args.run_name:
        from graph_building.paths import AGENT_LOG_NAME, RUN_DIR

        run_path = RUN_DIR / args.run_name
        run_path.mkdir(parents=True, exist_ok=True)
        (run_path / AGENT_LOG_NAME).touch()
    from graph_building.runner import AgentRunner

    runner = AgentRunner(
        args.agent,
        run_name=args.run_name,
        fork_from=args.fork,
        continue_from=args.continue_from,
        user_prompt=getattr(args, "prompt", None),
    )
    runner.run()
    print(f"run finished: {runner.loader.run_path}")
    return 0


def cmd_viewer(args: argparse.Namespace) -> int:
    _repo_cwd()
    import uvicorn

    from app.config import settings

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=int(args.port or settings.api_port),
        reload=False,
    )
    return 0


def cmd_repeatability(args: argparse.Namespace) -> int:
    _repo_cwd()
    from graph_building.repeatability import main as repeat_main

    graph_a = str(_graphml_path(args.run_a))
    graph_b = str(_graphml_path(args.run_b))
    argv = [graph_a, graph_b]
    if getattr(args, "match_diagnoses", False):
        argv.append("--match-diagnoses")
    if args.output:
        argv.extend(["-o", args.output])
    return int(repeat_main(argv))


def _price(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    return "free" if value == 0 else f"${value:.4g}{unit}"


def cmd_llm_vision_models(args: argparse.Namespace) -> int:
    _repo_cwd()
    import json

    from ecgpipeline.llm_settings import list_vision_models

    result = list_vision_models(refresh=args.refresh)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if not result["offline"] or result["models"] else 1
    if result["offline"]:
        title = (result.get("error") or {}).get("title", "OpenRouter unreachable")
        print(f"offline: {title}" + (" (showing cached list)" if result["models"] else ""), file=sys.stderr)
    models = result["models"]
    if args.sort == "price":
        models = sorted(models, key=lambda m: (m["pricing_prompt_per_million"] is None, m["pricing_prompt_per_million"] or 0))
    for m in models:
        print(
            f"{m['id']}\t{m['name']}\tin {_price(m['pricing_prompt_per_million'], '/M')}"
            f"\tout {_price(m['pricing_completion_per_million'], '/M')}"
            f"\timage {_price(m['pricing_image_per_image'], '/img')}"
        )
    current = result["current"]
    print(f"{len(models)} vision models; source_vision = {current['saved'] or '(default: ' + (current['default_model'] or 'unset') + ')'}",
          file=sys.stderr)
    return 0 if models else 1


def cmd_llm_vision_get(_args: argparse.Namespace) -> int:
    _repo_cwd()
    from ecgpipeline.llm_settings import get_source_vision_model

    current = get_source_vision_model()
    print(current["saved"] or "")
    print(f"effective: {current['effective'] or '(none)'}", file=sys.stderr)
    return 0


def cmd_llm_vision_set(args: argparse.Namespace) -> int:
    _repo_cwd()
    from ecgpipeline.llm_settings import get_source_vision_model, list_vision_models, set_source_vision_model

    model = (args.model or "").strip()
    if model and not args.no_check:
        listing = list_vision_models()
        ids = {m["id"] for m in listing["models"]}
        if ids and model not in ids:
            if listing.get("provider") == "local":
                note = "is not in the local vision list"
            else:
                note = "is not an OpenRouter image-input model"
            print(f"{model!r} {note} (use --no-check to save anyway).", file=sys.stderr)
            return 2
    set_source_vision_model(model)
    current = get_source_vision_model()
    print(f"source_vision = {current['saved'] or '(default model)'}; effective: {current['effective'] or '(none)'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from ecgpipeline.paths import AGENTS_DIR, repo_relative

    parser = argparse.ArgumentParser(
        prog="ecgpipeline",
        description="Literature → knowledge graph → ECG diagnosis → evaluation",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    documents = sub.add_parser("documents", help="Phase 1: extract literature → JSONL")
    documents_sub = documents.add_subparsers(dest="documents_cmd", required=True)
    documents_sub.add_parser("build", help="Build the next generated_documents version for every book").set_defaults(
        func=cmd_documents_build
    )
    ingest_scans = documents_sub.add_parser(
        "ingest-scans",
        help="Opt-in: send PDF pages with no text layer through the vision model",
    )
    ingest_scans.add_argument("package", help="Literature package name or directory")
    ingest_scans.add_argument("--version", default=None, help="Extractor version folder (default: preferred or latest)")
    ingest_scans.add_argument("--run-dir", default=None, help="Directory for run_manifest.json and run_log.jsonl")
    ingest_scans.add_argument(
        "--min-chars",
        type=int,
        default=40,
        help="Text-layer length below which a page is sent (default: 40 non-whitespace characters)",
    )
    ingest_scans.add_argument(
        "--dry-run",
        action="store_true",
        help="List the pages that would be sent without calling a model",
    )
    ingest_scans.set_defaults(func=cmd_documents_ingest_scans)

    agents = sub.add_parser("agents", help="Phase 2: extract a knowledge graph")
    agents_sub = agents.add_subparsers(dest="agents_cmd", required=True)
    agents_run = agents_sub.add_parser(
        "run", help=f"Run an agent package under {repo_relative(AGENTS_DIR)}"
    )
    agents_run.add_argument("agent", help="Agent folder name, e.g. V2")
    agents_run.add_argument("--run-name", dest="run_name", default=None, help="Reuse this run folder name")
    agents_run.add_argument("--fork", default=None, help="Parent run folder name")
    agents_run.add_argument(
        "--continue-from",
        default=None,
        dest="continue_from",
        help="Resume a stopped or finished run (copies continuation artifacts)",
    )
    agents_run.add_argument(
        "--prompt",
        default=None,
        dest="prompt",
        help="Optional operator instructions written to operator_prompt.md",
    )
    agents_run.set_defaults(func=cmd_agents_run)

    viewer = sub.add_parser("viewer", help="Phase 3: start the Graph Viewer API (no --reload)")
    viewer.add_argument("--host", default="127.0.0.1")
    viewer.add_argument("--port", default=None)
    viewer.set_defaults(func=cmd_viewer)

    repeat = sub.add_parser("repeatability", help="Compare two graph-building runs")
    repeat.add_argument("run_a")
    repeat.add_argument("run_b")
    repeat.add_argument("-o", "--output", default="")
    repeat.add_argument(
        "--match-diagnoses",
        action="store_true",
        help="Run the diagnosis matcher and replace the saved decisions for this pair.",
    )
    repeat.set_defaults(func=cmd_repeatability)

    llm = sub.add_parser("llm", help="LLM model settings (same store as the viewer panel)")
    llm_sub = llm.add_subparsers(dest="llm_cmd", required=True)
    vision_models = llm_sub.add_parser("vision-models", help="List OpenRouter models that accept images")
    vision_models.add_argument("--refresh", action="store_true", help="Bypass the server-side cache")
    vision_models.add_argument("--sort", choices=["name", "price"], default="name")
    vision_models.add_argument("--json", action="store_true")
    vision_models.set_defaults(func=cmd_llm_vision_models)
    vision_get = llm_sub.add_parser("get-vision", help="Print the saved source_vision model ('' = default)")
    vision_get.set_defaults(func=cmd_llm_vision_get)
    vision_set = llm_sub.add_parser("set-vision", help="Set the source_vision model; '' resets to the default")
    vision_set.add_argument("model")
    vision_set.add_argument("--no-check", action="store_true", help="Skip the vision-catalog check")
    vision_set.set_defaults(func=cmd_llm_vision_set)

    from ecgpipeline.cli_app import add_app_commands
    from ecgpipeline.cli_datasets import add_datasets_commands

    add_app_commands(sub)
    add_datasets_commands(sub)

    cache = sub.add_parser("cache", help="Content-hash cache rekey and legacy cleanup (STA-277)")
    cache_sub = cache.add_subparsers(dest="cache_cmd", required=True)
    rekey = cache_sub.add_parser("rekey", help="Move paid-cache entries that recorded every input")
    rekey_mode = rekey.add_mutually_exclusive_group(required=True)
    rekey_mode.add_argument("--dry-run", action="store_true", help="Print per-cache counts; do not move")
    rekey_mode.add_argument("--apply", action="store_true", help="Apply a dry run recorded in this session")
    rekey.set_defaults(func=cmd_cache_rekey)
    clear = cache_sub.add_parser("clear", help="Remove old cache entries")
    clear.add_argument(
        "--legacy",
        nargs="*",
        metavar="CACHE",
        help="Remove legacy entries (default older than 90 days). Optional names: delineation rules",
    )
    clear.add_argument("--days", type=int, default=90, help="Age in days for --legacy (default 90)")
    clear.set_defaults(func=cmd_cache_clear)
    return parser


def cmd_cache_rekey(args: argparse.Namespace) -> int:
    _repo_cwd()
    from app.cache_cli import rekey

    try:
        result = rekey(apply=bool(args.apply))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    caches = result.get("caches") or {}
    for name, counts in caches.items():
        print(
            f"{name}: would_move={counts.get('would_move', 0)} "
            f"legacy={counts.get('legacy', 0)} "
            f"missing_signal={counts.get('missing_signal', 0)}"
        )
        for item in result.get("items") or []:
            if item.get("cache") != name:
                continue
            status = str(item.get("status") or "")
            extra = ""
            if status == "legacy":
                extra = " missing=" + ",".join(item.get("missing_inputs") or [])
            elif status == "missing_signal":
                extra = f" signal={item.get('signal_id')}"
            print(f"  {status} {item.get('path')}{extra}")
    if args.apply:
        print(f"moved {int(result.get('moved') or 0)}")
    else:
        print(f"would_move {int(result.get('would_move') or 0)}")
    return 0


def cmd_cache_clear(args: argparse.Namespace) -> int:
    _repo_cwd()
    if args.legacy is None:
        print("cache clear requires --legacy", file=sys.stderr)
        return 2
    from app.cache_cli import clear_legacy

    result = clear_legacy(days=int(args.days), caches=list(args.legacy))
    print(f"removed {result['count']} (older than {result['days']} days)")
    for path in result.get("removed") or []:
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    from delineation.errors import DelineatorRefusal
    from symptom_detection.delineation_runtime import reject_removed_delineation_env

    try:
        reject_removed_delineation_env()
    except DelineatorRefusal as exc:
        print(exc.reason, file=sys.stderr)
        return 1
    parser = build_parser()
    args = parser.parse_args(argv)
    from app.app_bind import bind_app_layer

    bind_app_layer()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
