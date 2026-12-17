from pathlib import Path
from typing import Literal

from graph_building.GraphBuilder import GraphBuilder
from graph_building.corpus import load_section_by_source_id
from dotenv import load_dotenv
from agent_harness.prompt_cache import configure_builder_prompt_cache
from ecgpipeline.llm_settings import chat_openai, connection_for
from ecgpipeline.paths import REPO_ROOT

from graph_building.tools import (
    get_book_tools,
    get_memory_tools,
    get_skill_tools,
    get_graph_building_tools,
)

from graph_building.paths import (
    generate_run_name,
    RUN_DIR
)


def _section_text_for_quote(source_id: str) -> str | None:
    document = load_section_by_source_id(source_id)
    if document is None:
        return None
    return document.page_content or ""


def _section_record_for_quote(section_id: str):
    from kb.quote_spans import record_from_document

    document = load_section_by_source_id(section_id)
    if document is None:
        return None
    return record_from_document(document, section_id)


class AgentLoader:
    def __init__(self, run_name: str | Path | None = None):
        load_dotenv(REPO_ROOT / ".env")
        conn = connection_for("kb_building")
        self.llm = chat_openai("kb_building", extra_headers={"X-Title": "KGBuilder"})
        self.KG_builder = GraphBuilder(logging_level="INFO")
        self.KG_builder.set_section_text_lookup(_section_text_for_quote)
        self.KG_builder.set_section_record_lookup(_section_record_for_quote)
        if run_name is not None:
            self.run_name = Path(run_name)
            self.run_path = RUN_DIR / self.run_name
        else:
            self.start_new_run()
        session_id = self.run_name.name if hasattr(self.run_name, "name") else str(self.run_name)
        if conn.openrouter:
            headers = dict(self.llm.default_headers or {})
            headers["X-Session-Id"] = session_id
            self.llm.default_headers = headers
            configure_builder_prompt_cache(self.llm, session_id)
        
    def start_new_run(self):
        self.run_name = generate_run_name()
        self.run_path = RUN_DIR / self.run_name
        
        return self
        
    def get_tools(self, categories: list[Literal["book", "memory", "skill", "graph_building"]]) -> list:
        tools = []
        for category in categories:
            tools.extend(self._get_tools(category))
        return tools
        
    def _get_tools(self, category:Literal["book", "memory", "skill", "graph_building"]) -> list:
        if not hasattr(self, "run_name"):
            raise ValueError("Run name not set. Please call start_new_run() before getting memory tools.")
        if category == "book":
            return get_book_tools()
        elif category == "memory":
            return get_memory_tools(self.run_name)
        elif category == "skill":
            return get_skill_tools(self.run_name)
        elif category == "graph_building":
            return get_graph_building_tools(self.KG_builder)
        