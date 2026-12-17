"""Queued invoice extraction with opt-in synchronous responses."""
from typing import Annotated
import logging
import os
import re

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, Response, UploadFile

from server.schemas import InvoiceExtractionResponse, InvoiceJobResponse, JobStatus
from server.services.invoice_jobs import invoice_jobs
from server.services.invoices import (
    InvoiceProcessor, InvalidInvoiceError, UnsupportedInvoiceError, InvoiceTooLargeError,
)

router = APIRouter(prefix="/invoices", tags=["Invoices"])
logger = logging.getLogger(__name__)
processor = InvoiceProcessor()


@router.post("/jobs", response_model=InvoiceJobResponse, status_code=202,
             summary="Upload an invoice for background processing (recommended behind Cloudflare)")
def create_invoice_job(
    file: Annotated[UploadFile, File(description="Invoice PDF")],
    response: Response,
    notes: Annotated[str | None, Form(
        max_length=5000,
        description="Optional user context used with item descriptions during HS/HTS retrieval.",
    )] = None,
) -> InvoiceJobResponse:
    try:
        job = invoice_jobs.create(file.file, file.filename, notes=notes)
        response.headers["Location"] = f"/api/v1/invoices/jobs/{job.job_id}"
        response.headers["Retry-After"] = "2"
        return job
    except InvoiceTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedInvoiceError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InvalidInvoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        file.file.close()


@router.get("/jobs/{job_id}", response_model=InvoiceJobResponse,
            summary="Get invoice job progress and the final extracted JSON")
def get_invoice_job(job_id: str, response: Response, background_tasks: BackgroundTasks) -> InvoiceJobResponse:
    response.headers["Cache-Control"] = "no-store"
    try:
        job = invoice_jobs.get(job_id)
        if job.status == JobStatus.SUCCEEDED:
            background_tasks.add_task(invoice_jobs.cleanup_delivered, job_id)
        return job
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Invoice job not found") from exc


@router.get("/jobs/{job_id}/result", response_model=InvoiceExtractionResponse,
            summary="Get the invoice JSON saved in PostgreSQL for a completed job")
def get_saved_invoice_result(job_id: str, response: Response) -> InvoiceExtractionResponse:
    headers = {"Cache-Control": "no-store"}
    db_enabled = os.getenv("INVOICE_DB_ENABLED", "true").lower() in {"true", "1", "yes"}
    if not db_enabled or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(status_code=404, detail="Saved invoice result not found", headers=headers)

    from storage.db import connect
    from storage.repository import lookup_job_extraction

    try:
        with connect(create_if_missing=False) as connection:
            result = lookup_job_extraction(connection, job_id)
        if result is not None:
            response.headers.update(headers)
            return InvoiceExtractionResponse.model_validate(result)
    except Exception as exc:
        logger.error("Could not retrieve saved invoice result for job %s: %s", job_id, type(exc).__name__)
        raise HTTPException(status_code=502, detail="Could not retrieve saved invoice result", headers=headers) from exc
    raise HTTPException(status_code=404, detail="Saved invoice result not found", headers=headers)


@router.post(
    "/extract",
    response_model=InvoiceJobResponse | InvoiceExtractionResponse,
    summary="Queue invoice extraction; use wait=true only for synchronous clients",
    responses={
        202: {"model": InvoiceJobResponse, "description": "PDF accepted for background extraction"},
        413: {"description": "Invoice exceeds the configured upload limit"},
        415: {"description": "A .pdf file is required"},
        422: {"description": "Missing file, invalid PDF, or password-protected PDF"},
        502: {"description": "AI extraction or tariff retrieval failed"},
    },
)
def extract_invoice(
    file: Annotated[UploadFile, File(description="Invoice PDF")],
    response: Response,
    wait: Annotated[bool, Query(description="Wait for final JSON; long requests can exceed proxy timeouts")] = False,
    notes: Annotated[str | None, Form(
        max_length=5000,
        description="Optional user context used with item descriptions during HS/HTS retrieval.",
    )] = None,
) -> InvoiceJobResponse | InvoiceExtractionResponse:
    """Return a tracked job by default; opt in to waiting for final invoice JSON."""
    if not wait:
        # Reuse upload validation, persistence, queueing, and stream closure.
        job = create_invoice_job(file, response, notes)
        response.status_code = 202
        return job
    try:
        result = processor.process(file.file, file.filename, notes=notes)
        return InvoiceExtractionResponse.model_validate(result)
    except InvoiceTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedInvoiceError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InvalidInvoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Invoice AI pipeline failed")
        raise HTTPException(status_code=502, detail="Invoice extraction failed. Check the server logs for details.") from exc
    finally:
        file.file.close()
