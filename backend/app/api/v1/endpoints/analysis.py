import logging
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from fastapi.responses import JSONResponse

from app.core.analysis_errors import AnalysisMissing
from app.repositories.analysis import analysis_lock
from app.schemas.analysis import AnalysisRecord
from app.services.ai_provider import CompatibleAI
from app.services.analysis import AnalysisService
from app.services.documents import DocumentService, document_service


logger = logging.getLogger("formsathi.analysis")
router = APIRouter(prefix="/documents", tags=["Document intelligence"])


def analysis_service(
    docs: Annotated[DocumentService, Depends(document_service)],
) -> AnalysisService:
    return AnalysisService(docs.config, docs.repository, CompatibleAI(docs.config))


Service = Annotated[AnalysisService, Depends(analysis_service)]


def run_analysis(service: AnalysisService, document_id: UUID) -> None:
    try:
        service.analyze(document_id)
    except Exception as exc:
        # The service persists a safe failure record. Log only the exception
        # class and document ID; provider messages and document text stay private.
        logger.error(
            "Background analysis failed: document_id=%s error_type=%s",
            document_id,
            type(exc).__name__,
        )


@router.post(
    "/{document_id}/analyze",
    responses={202: {"model": AnalysisRecord, "description": "Analysis accepted"}},
)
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

    # Serialize the check-and-create operation with analysis and deletion. This
    # prevents two requests in this process from scheduling the same document.
    with analysis_lock(document_id):
        document = service.documents.get(document_id)
        try:
            existing = service.results.get(document_id)
        except AnalysisMissing:
            existing = None

        if existing is not None and existing.status == "processing":
            return existing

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
        # Persist before scheduling: clients can poll immediately after 202.
        service.results.put(record)
        background_tasks.add_task(run_analysis, service, document_id)

    return JSONResponse(status_code=202, content=record.model_dump(mode="json"))


@router.get("/{document_id}/analysis")
def analysis(document_id: UUID, service: Service) -> AnalysisRecord:
    return service.get(document_id)
