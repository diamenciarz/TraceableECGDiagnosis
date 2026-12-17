from fastapi import APIRouter, Query

router = APIRouter()


@router.get("/api/wiki/index")
def wiki_index_view(
    graph: str = Query("", description="Path relative to GRAPH_ROOT"),
    session: str = Query("", description="Case session id"),
) -> list:
    from app.wiki_service import get_wiki_index

    return get_wiki_index(graph=graph, session=session)


@router.get("/api/wiki/{page_type}/{node_id:path}")
def wiki_page_view(
    page_type: str,
    node_id: str,
    graph: str = Query("", description="Path relative to GRAPH_ROOT"),
    run: str = Query("", description="Reasoning run path"),
    session: str = Query("", description="Case session id"),
    audience: str = Query("clinician", description="clinician or developer"),
) -> dict:
    from app.wiki_service import get_wiki_page

    return get_wiki_page(page_type, node_id, graph=graph, run=run, session=session, audience=audience)
