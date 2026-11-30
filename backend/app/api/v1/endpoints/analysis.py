from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from fastapi.responses import JSONResponse

from app.schemas.analysis import AnalysisRecord
from app.services.ai_provider import CompatibleAI
from app.services.analysis import AnalysisService
from app.services.documents import DocumentService, document_service


router = APIRouter(prefix="/documents", tags=["Document intelligence"])


def analysis_service(
    docs: Annotated[DocumentService, Depends(document_service)],
) -> AnalysisService:
    return AnalysisService(docs.config, docs.repository, CompatibleAI(docs.config))


Service = Annotated[AnalysisService, Depends(analysis_service)]


def run_analysis(service: AnalysisService, document_id: UUID) -> None:
    try:
        service.analyze(document_id)
    except Exception:
        # AnalysisService persists the failure state; this task must not affect
        # the response that has already been sent to the client.
        return


@router.post("/{document_id}/analyze")
def analyze(
    document_id: UUID,
    background_tasks: BackgroundTasks,
    service: Service,
    background: bool = Query(
        default=False,
        description="Return immediately and run analysis in the background.",
    ),
) -> AnalysisRecord:
    if not background:
        return service.analyze(document_id)

    document = service.documents.get(document_id)
    try:
        existing = service.results.get(document_id)
        if existing.status == "processing":
            return existing
    except Exception:
        pass

    now = datetime.now(UTC)
    record = AnalysisRecord(
        document_id=document_id,
        provider=service.config.ai_provider,
        model=service.config.ai_model,
        status="processing",
        created_at=now,
        updated_at=now,
        warnings=list(document.metadata.warnings),
    )
    service.results.put(record)
    background_tasks.add_task(run_analysis, service, document_id)
    return JSONResponse(status_code=202, content=record.model_dump(mode="json"))


@router.get("/{document_id}/analysis")
def analysis(document_id: UUID, service: Service) -> AnalysisRecord:
    return service.get(document_id)
