import random
import re
from difflib import SequenceMatcher
import time
import unicodedata
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.core.analysis_errors import (
    AnalysisLimit,
    ConfigurationError,
    InvalidOutput,
    ProviderBusy,
    ProviderError,
    ProviderInvalidRequest,
    ProviderQuotaExceeded,
    SourceUnavailable,
)
from app.core.exceptions import ApplicationError
from app.repositories.analysis import AnalysisRepository, analysis_lock
from app.repositories.documents import DocumentRepository
from app.schemas.analysis import AnalysisRecord, Eligibility, Extraction, Fact
from app.schemas.documents import PageResult
from app.services.ai_provider import AIProvider
from app.services.analysis_chunks import Chunk, plan, source
from app.services.analysis_diagnostics import (
    log_failure,
    log_success,
    note,
    response_info,
)
from app.services.analysis_merge import merge


def retry_delay(attempt: int, rate_limited: bool = False) -> float:
    # Exponential backoff with jitter. Honor Retry-After up to one minute so
    # that a 429 response does not cause an immediate retry storm.
    base = 10.0 if rate_limited else 1.0
    cap = min(60.0, base * (2 ** (attempt - 1)))
    delay = random.uniform(cap / 2, cap)
    retry_after = (response_info.get() or {}).get("retry_after_seconds")
    if isinstance(retry_after, (int, float)):
        delay = max(delay, min(60.0, retry_after))
    return round(delay, 3)


def _normalize_evidence(text: str, *, punctuation: bool = False) -> str:
    """Normalize harmless Unicode, whitespace, and optionally punctuation differences."""
    value = unicodedata.normalize("NFKC", " ".join(text.split())).casefold()
    if punctuation:
        value = "".join(
            char for char in value
            if not unicodedata.category(char).startswith("P")
        )
    return value



def _fuzzy_excerpt_match(quote: str, text: str) -> bool:
    """Conservative matching for small OCR/formatting differences."""
    q = _normalize_evidence(quote, punctuation=True)
    t = _normalize_evidence(text, punctuation=True)
    if not q or not t:
        return False
    if q in t:
        return True
    q_words = q.split()
    t_words = t.split()
    if len(q_words) < 8:
        return False
    target = len(q_words)
    low = max(1, max(target - 3, int(target * 0.8)))
    high = min(len(t_words), target + max(3, int(target * 0.2)))
    for size in range(low, high + 1):
        for start in range(len(t_words) - size + 1):
            candidate = " ".join(t_words[start:start + size])
            if SequenceMatcher(None, q, candidate).ratio() >= 0.88:
                return True
    return False

def verify(
    node: object,
    key: UUID,
    pages: dict[int, PageResult],
    chunk: Chunk,
    eligibility: bool = False,
    path: str = "result",
) -> None:
    if isinstance(node, Fact):
        ev = node.evidence
        if ev.source_document_id != key:
            raise InvalidOutput("wrong_document_id", path)
        if ev.page_number not in pages:
            raise InvalidOutput("invalid_page", path)
        page = pages[ev.page_number]
        chunk_text = chunk.get(ev.page_number, "")
        exact_chunk_match = ev.page_number in chunk and ev.text in chunk_text
        normalized_quote = _normalize_evidence(ev.text)
        normalized_chunk = _normalize_evidence(chunk_text)
        normalized_chunk_match = bool(
            ev.page_number in chunk
            and normalized_quote
            and normalized_quote in normalized_chunk
        )
        punctuation_quote = _normalize_evidence(ev.text, punctuation=True)
        punctuation_chunk = _normalize_evidence(chunk_text, punctuation=True)
        punctuation_chunk_match = bool(
            ev.page_number in chunk
            and punctuation_quote
            and punctuation_quote in punctuation_chunk
        )
        fuzzy_chunk_match = bool(ev.page_number in chunk and _fuzzy_excerpt_match(ev.text, chunk_text))
        chunk_match = exact_chunk_match or normalized_chunk_match or punctuation_chunk_match or fuzzy_chunk_match
        if not chunk_match:
            if any(ev.text in item.extracted_text for item in pages.values()):
                raise InvalidOutput("wrong_page", path)
            page_normalized = _normalize_evidence(page.extracted_text)
            page_punctuation = _normalize_evidence(
                page.extracted_text, punctuation=True
            )
            found_on_page = bool(
                ev.text in page.extracted_text
                or (normalized_quote and normalized_quote in page_normalized)
                or (punctuation_quote and punctuation_quote in page_punctuation)
                or _fuzzy_excerpt_match(ev.text, page.extracted_text)
            )
            if not found_on_page:
                raise InvalidOutput("excerpt_not_found", path)
            # Page-verified quotes outside a chunk are retained for manual review.
            outside_chunk = True
        else:
            outside_chunk = False

        exact_page_match = ev.text in page.extracted_text
        normalized_page = _normalize_evidence(page.extracted_text)
        punctuation_page = _normalize_evidence(
            page.extracted_text, punctuation=True
        )
        normalized_page_match = bool(
            normalized_quote and normalized_quote in normalized_page
        )
        punctuation_page_match = bool(
            punctuation_quote and punctuation_quote in punctuation_page
        )
        fuzzy_page_match = _fuzzy_excerpt_match(ev.text, page.extracted_text)
        if not (exact_page_match or normalized_page_match or punctuation_page_match or fuzzy_page_match):
            raise InvalidOutput("excerpt_not_found", path)

        normalized_value = _normalize_evidence(node.value)
        if not normalized_value or normalized_value not in normalized_quote:
            raise InvalidOutput("unsupported_fact", path)
        if ev.additional_evidence:
            raise InvalidOutput("unexpected_extra_citations", path)
        if eligibility and node.status == "inferred":
            raise InvalidOutput("inferred_eligibility", path)
        if (
            not exact_chunk_match
            or not exact_page_match
            or fuzzy_chunk_match
            or fuzzy_page_match
            or node.status != "explicit"
            or page.extraction_method == "ocr"
            or page.warnings
            or ev.confidence < 0.8
            or outside_chunk
        ):
            ev.verification_required = True
    elif isinstance(node, BaseModel):
        for field in type(node).model_fields:
            verify(
                getattr(node, field),
                key,
                pages,
                chunk,
                eligibility or isinstance(node, Eligibility),
                f"{path}.{field}",
            )
    elif isinstance(node, list):
        for i, item in enumerate(node):
            verify(item, key, pages, chunk, eligibility, f"{path}[{i}]")


_FIELDS = {
    k
    for definition in Extraction.model_json_schema()["$defs"].values()
    for k in definition.get("properties", {})
} | set(Extraction.model_fields)


def parse_output(raw: str, key: UUID) -> Extraction:
    text = raw.strip()
    note(content_chars=len(raw), empty=not text)
    if not text:
        raise InvalidOutput("empty_content")
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.I | re.S)
    if fenced:
        text = fenced[1]
    try:
        return Extraction.model_validate_json(text, context={"source_id": key})
    except ValidationError as exc:
        errors = exc.errors(
            include_url=False, include_context=False, include_input=False
        )
        invalid_json = errors[0]["type"] == "json_invalid"
        note(json_parse_failed=invalid_json, validation_errors=len(errors))
        # loc may contain keys chosen by the model; redact unknown components.
        details = [
            (
                ".".join(
                    str(k) if isinstance(k, int) or k in _FIELDS else "<unknown>"
                    for k in e["loc"]
                ),
                e["type"],
            )
            for e in errors[:6]
        ]
        raise InvalidOutput(
            "invalid_json" if invalid_json else "schema_mismatch", str(details)
        ) from None


PROCESSING_STALE_AFTER = timedelta(minutes=15)


class AnalysisService:
    def __init__(
        self, config: Settings, documents: DocumentRepository, provider: AIProvider
    ):
        self.config = config
        self.documents = documents
        self.results = AnalysisRepository(config.document_storage_dir)
        self.provider = provider

    def get(self, key: UUID) -> AnalysisRecord:
        self.documents.get(key)
        record = self.results.get(key)
        # FastAPI BackgroundTasks are process-local. If a worker exits after
        # accepting a job, make the persisted record recoverable instead of
        # leaving clients polling "processing" forever. Chunk progress refreshes
        # updated_at, so a healthy long-running analysis keeps its lease alive.
        if (
            record.status == "processing"
            and datetime.now(UTC) - record.updated_at > PROCESSING_STALE_AFTER
        ):
            record.status = "failed"
            record.error = (
                "The analysis worker stopped before completing this job. "
                "Please retry the analysis."
            )
            record.updated_at = datetime.now(UTC)
            self.results.put(record)
        return record

    def analyze(self, key: UUID) -> AnalysisRecord:
        with analysis_lock(key):
            doc = self.documents.get(key)
            now = datetime.now(UTC)
            record = AnalysisRecord(
                document_id=key,
                provider=self.config.ai_provider,
                model=self.config.ai_model,
                status="processing",
                created_at=now,
                updated_at=now,
                warnings=list(doc.metadata.warnings),
            )
            self.results.put(record)
            try:
                pages = {
                    p.page_number: p for p in doc.pages if p.extracted_text.strip()
                }
                if doc.metadata.processing_status != "completed" or not pages:
                    raise SourceUnavailable()
                if (
                    sum(len(p.extracted_text) for p in pages.values())
                    > self.config.ai_max_input_chars
                ):
                    raise AnalysisLimit()
                # Smaller chunks reduce provider truncation and evidence mismatches on free models.
                chunk_budget = min(self.config.ai_chunk_chars, 2200)
                chunks = plan(key, pages, chunk_budget)
                record.total_chunks = len(chunks)
                last_error = None
                for number, chunk in enumerate(chunks, 1):
                    record.current_chunk = number
                    record.updated_at = datetime.now(UTC)
                    self.results.put(record)
                    result = None
                    chunk_attempt_limit = self.config.ai_max_retries + 1
                    retry_feedback = None
                    for attempt in range(1, chunk_attempt_limit + 1):
                        token = response_info.set({})
                        chunk_error = None
                        should_retry = False
                        try:
                            request_source = source(key, chunk)
                            if retry_feedback:
                                feedback = retry_feedback
                                payload = json.loads(request_source)
                                payload["validation_feedback"] = feedback
                                request_source = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                            raw = self.provider.extract(request_source)
                            result = parse_output(raw, key)
                            verify(result, key, pages, chunk)
                            log_success(
                                self.config, number, attempt, self.config.ai_max_retries
                            )
                        except InvalidOutput as exc:
                            result = None
                            chunk_error = exc
                            retry_feedback = {
                                    "excerpt_not_found": "Every evidence quote must be copied verbatim from the page text in this request. Do not paraphrase or quote outside these pages. Use fewer facts if needed.",
                                    "unsupported_fact": "Each fact value must be a literal substring of its own evidence quote. Remove facts that cannot be supported verbatim.",
                                    "wrong_page": "Use only the page number corresponding to the quote. Do not cite a different page.",
                                    "schema_mismatch": "Return the exact required JSON schema only. Every fact must have value, status, and evidence fields. No extra keys.",
                                    "invalid_json": "Return valid JSON only, with no markdown fences or explanatory text.",
                                    "truncated": "Return a smaller extraction with fewer facts so the JSON finishes. Never truncate or omit closing braces.",
                                }.get(exc.reason, "Correct the prior validation failure. Return fewer facts and exact evidence quotes if necessary.")
                            temporary = exc.reason in {
                                "empty_content",
                                "invalid_envelope_json",
                                "invalid_envelope_shape",
                                "invalid_json",
                                "excerpt_not_found",
                                "unsupported_fact",
                                "outside_submitted_chunk",
                                "wrong_page",
                                "schema_mismatch",
                                "truncated",
                                "unexpected_finish_reason",
                                "invalid_content_type",
                                "response_size_limit",
                            }
                            should_retry = temporary and attempt < chunk_attempt_limit
                            delay = retry_delay(attempt) if should_retry else None
                            log_failure(
                                self.config,
                                number,
                                exc,
                                attempt=attempt,
                                retry_decision=(
                                    "scheduled"
                                    if should_retry
                                    else "exhausted"
                                    if temporary and self.config.ai_max_retries
                                    else "none"
                                ),
                                temporary=temporary,
                                retries=self.config.ai_max_retries,
                                retry_delay_seconds=delay,
                            )
                        except (ConfigurationError, ProviderError) as exc:
                            temporary = not isinstance(
                                exc, (ProviderInvalidRequest, ProviderQuotaExceeded)
                            )
                            should_retry = temporary and attempt < chunk_attempt_limit
                            delay = (
                                retry_delay(attempt, isinstance(exc, ProviderBusy))
                                if should_retry
                                else None
                            )
                            log_failure(
                                self.config,
                                number,
                                exc,
                                attempt=attempt,
                                retry_decision=(
                                    "scheduled"
                                    if should_retry
                                    else "exhausted"
                                    if temporary and self.config.ai_max_retries
                                    else "none"
                                ),
                                temporary=temporary,
                                retries=self.config.ai_max_retries,
                                retry_delay_seconds=delay,
                            )
                            chunk_error = exc
                        finally:
                            response_info.reset(token)
                        if should_retry:
                            time.sleep(delay or 0)
                            continue
                        if result is None and isinstance(
                            chunk_error,
                            (
                                ConfigurationError,
                                ProviderInvalidRequest,
                                ProviderQuotaExceeded,
                            ),
                        ):
                            break
                        if result is None:
                            break
                        if result is not None:
                            break
                    if result is not None:
                        record.result = merge(record.result, result)
                        record.completed_chunks += 1
                    else:
                        record.failed_chunks.append(number)
                        if chunk_error is None:
                            chunk_error = last_error
                        last_error = chunk_error
                        record.warnings.append(
                            f"Chunk {number} (pages {min(chunk)}–{max(chunk)}): "
                            f"{last_error.code}. {last_error.public_message}"
                        )
                        if isinstance(
                            last_error,
                            (
                                ConfigurationError,
                                ProviderQuotaExceeded,
                            ),
                        ):
                            break
                if last_error:
                    if not record.completed_chunks:
                        raise last_error
                    record.status = "partial"
                    record.error = (
                        "Incomplete coverage. See chunk progress and warnings."
                    )
                else:
                    record.status = "completed"
            except ApplicationError as exc:
                record.status = "failed"
                record.error = exc.public_message
                raise
            except Exception:
                record.status = "failed"
                record.error = "Analysis could not be completed."
                raise
            finally:
                record.updated_at = datetime.now(UTC)
                self.results.put(record)
            return record
