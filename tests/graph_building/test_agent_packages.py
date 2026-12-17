def test_make_spawn_tools_accepts_audit_and_structured_briefs():
    import inspect

    from graph_building.subagents import make_spawn_tools

    params = inspect.signature(make_spawn_tools).parameters
    for name in (
        "structured_briefs",
        "audit_prompt",
        "audit_skills",
        "research_skills",
        "graph_skills",
        "extra_audit_tools",
    ):
        assert name in params
