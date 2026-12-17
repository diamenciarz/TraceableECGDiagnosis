from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import FileResponse

from app.config import settings
from app.annotations import (
    AnnotationsPutRequest,
    read_signal_annotations,
    update_signal_annotations,
)
from app.models import (
    PatientDocumentLinkRequest,
    PatientDocumentNameRequest,
    PatientDocumentTextRequest,
    PatientNameRequest,
    SignalContextTextRequest,
)
from app.patient_assignment import get_patient_records
from app.patients import (
    add_patient_documents,
    add_signal_context,
    create_patient,
    delete_patient,
    delete_patient_signal,
    delete_signal_context,
    list_patients,
    read_signal_context,
    remove_patient_document,
    rename_patient,
    rename_patient_document,
    rename_patient_signal,
    reset_patient_document_text,
    reset_signal_context_text,
    update_patient_document_text,
    update_signal_context_text,
)
from app.signal_documents import resolve_document

router = APIRouter()


@router.get("/api/patients")
def get_patients():
    return list_patients(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
    )


@router.post("/api/patients")
def post_patient(request: PatientNameRequest):
    return create_patient(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        request.name,
    )


@router.patch("/api/patients/{patient_id}")
def patch_patient(patient_id: str, request: PatientNameRequest):
    return rename_patient(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        request.name,
    )


@router.delete("/api/patients/{patient_id}")
def delete_patient_route(patient_id: str):
    return delete_patient(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
    )


@router.post("/api/patients/{patient_id}/documents")
async def post_patient_documents(
    patient_id: str,
    files: list[UploadFile] = File(...),
):
    payloads: list[tuple[str, bytes]] = []
    for item in files:
        data = await item.read()
        payloads.append((item.filename or "document.txt", data))
    return add_patient_documents(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        payloads,
    )


@router.patch("/api/patients/{patient_id}/documents")
def patch_patient_document(patient_id: str, request: PatientDocumentNameRequest):
    return rename_patient_document(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        request.link,
        request.name,
    )


@router.delete("/api/patients/{patient_id}/documents")
def delete_patient_document_route(patient_id: str, link: str = Query(...)):
    return remove_patient_document(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        link,
    )


@router.patch("/api/patients/{patient_id}/signals")
def patch_patient_signal(
    patient_id: str,
    request: PatientNameRequest,
    signal_id: str = Query(..., description="Recording to rename"),
):
    return rename_patient_signal(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
        request.name,
    )


@router.delete("/api/patients/{patient_id}/signals")
def delete_patient_signal_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording to delete"),
):
    return delete_patient_signal(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
    )


@router.get("/api/patients/{patient_id}/records")
def get_patient_records_route(
    patient_id: str,
    signal: str = Query(..., description="Recording whose extracted records to read"),
    graph_path: str | None = Query(None, description="Knowledge base path when several caches exist"),
):
    return get_patient_records(
        settings.graph_root_resolved,
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal,
        graph_path,
    )


@router.get("/api/patients/{patient_id}/signals/context")
def get_signal_context_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording whose context to read"),
):
    return read_signal_context(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
    )


@router.post("/api/patients/{patient_id}/signals/context")
async def post_signal_context_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording that receives context"),
    file: UploadFile = File(..., description="Context .txt, .md, or .pdf"),
):
    data = await file.read()
    return add_signal_context(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
        file.filename or "context.txt",
        data,
    )


@router.put("/api/patients/{patient_id}/signals/context/text")
def put_signal_context_text_route(
    patient_id: str,
    request: SignalContextTextRequest,
    signal_id: str = Query(..., description="Recording whose context to edit"),
):
    return update_signal_context_text(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
        request.text,
    )


@router.post("/api/patients/{patient_id}/signals/context/text/reset")
def post_signal_context_text_reset_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording whose context to revert"),
):
    return reset_signal_context_text(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
    )


@router.delete("/api/patients/{patient_id}/signals/context")
def delete_signal_context_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording whose context to remove"),
):
    return delete_signal_context(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
    )


@router.get("/api/patients/{patient_id}/signals/annotations")
def get_signal_annotations_route(
    patient_id: str,
    signal_id: str = Query(..., description="Recording whose annotations to read"),
):
    return read_signal_annotations(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
    )


@router.put("/api/patients/{patient_id}/signals/annotations")
def put_signal_annotations_route(
    patient_id: str,
    request: AnnotationsPutRequest,
    signal_id: str = Query(..., description="Recording whose annotations to write"),
):
    return update_signal_annotations(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        signal_id,
        request,
    )


@router.put("/api/patients/{patient_id}/documents/text")
def put_patient_document_text(patient_id: str, request: PatientDocumentTextRequest):
    return update_patient_document_text(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        request.link,
        request.text,
    )


@router.post("/api/patients/{patient_id}/documents/text/reset")
def post_patient_document_text_reset(patient_id: str, request: PatientDocumentLinkRequest):
    return reset_patient_document_text(
        settings.signal_root_resolved,
        settings.uploaded_signal_root_resolved,
        patient_id,
        request.link,
    )


@router.get("/api/uploaded/documents/{name}")
def get_uploaded_document(name: str):
    path = resolve_document(settings.uploaded_signal_root_resolved, name)
    return FileResponse(path, filename=path.name, content_disposition_type="inline")
