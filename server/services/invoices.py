"""Upload validation and the adapter to the complete AI invoice pipeline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Callable
import logging
import os
from AI.performance import timed_pipeline

logger = logging.getLogger(__name__)


class InvalidInvoiceError(ValueError):
    """The uploaded content is not a readable, unencrypted invoice PDF."""


class UnsupportedInvoiceError(ValueError):
    """The uploaded filename does not identify a PDF."""


class InvoiceTooLargeError(ValueError):
    """The upload exceeds the configured file-size limit."""


class InvoiceProcessor:
    @staticmethod
    def validate_filename(filename: str | None) -> None:
        if not filename or Path(filename).suffix.lower() != ".pdf":
            raise UnsupportedInvoiceError("Upload an invoice with a .pdf filename")

    @staticmethod
    def upload_limit() -> int:
        max_bytes = int(os.getenv("INVOICE_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
        if max_bytes <= 0:
            raise RuntimeError("INVOICE_MAX_UPLOAD_BYTES must be positive")
        return max_bytes

    @timed_pipeline("validating_upload")
    def save_upload(self, stream: BinaryIO, filename: str | None, destination: Path) -> None:
        """Stage and validate a PDF before either synchronous or queued processing."""
        self.validate_filename(filename)
        max_bytes = self.upload_limit()
        total = 0
        with destination.open("wb") as output:
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise InvoiceTooLargeError(f"Invoice PDF exceeds the {max_bytes}-byte upload limit")
                output.write(chunk)
        if total == 0:
            raise InvalidInvoiceError("The uploaded PDF is empty")
        self._validate_pdf(destination)

    @timed_pipeline("invoice_request")
    def process(self, stream: BinaryIO, filename: str | None,
                progress: Callable[[str], None] | None = None, *, notes: str | None = None,
                output_path: Path | None = None, job_id: str | None = None) -> dict[str, Any]:
        self.validate_filename(filename)
        backend = os.getenv("INVOICE_TARIFF_BACKEND", "weaviate")
        if backend not in {"catalog", "weaviate"}:
            raise RuntimeError("INVOICE_TARIFF_BACKEND must be catalog or weaviate")

        # The user-provided filename never becomes a filesystem path. Each
        # request owns its PDF and intermediate artifacts until its response.
        with TemporaryDirectory(prefix="invoice_upload_") as folder:
            pdf = Path(folder) / "invoice.pdf"
            self.save_upload(stream, filename, pdf)

            # Lazy import: server startup and rejected uploads load no AI models.
            options = {"backend": backend}
            if notes is not None:
                options["notes"] = notes
            if progress is not None:
                options["progress"] = progress
            destination = Path(output_path) if output_path is not None else Path(folder) / "output"
            if os.getenv("INVOICE_DB_ENABLED", "true").lower() in {"true", "1", "yes"}:
                from storage.pipeline import extract_lookup_classify_store

                logger.info("Using database-aware invoice pipeline: filename=%s", filename)
                stored = extract_lookup_classify_store(
                    pdf, output_path=destination, source_filename=filename, job_id=job_id,
                    initialize_database=False, **options,
                )
                return stored["extraction"]
            logger.info("Using standard invoice pipeline: filename=%s", filename)
            from AI.main import doc_pipeline
            return doc_pipeline(pdf, destination, **options)

    @staticmethod
    def _validate_pdf(path: Path) -> None:
        import pymupdf
        from AI.utils import PDF_LOCK

        try:
            with PDF_LOCK, pymupdf.open(path) as document:
                if not document.is_pdf:
                    raise InvalidInvoiceError("The uploaded file is not a PDF")
                if document.needs_pass:
                    raise InvalidInvoiceError("Password-protected PDFs are not supported")
                if document.page_count == 0:
                    raise InvalidInvoiceError("The uploaded PDF has no pages")
                # Reject broken page trees before initializing models or the DB.
                for page in document:
                    _ = page.rect
        except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as exc:
            if isinstance(exc, InvalidInvoiceError):
                raise
            raise InvalidInvoiceError("The uploaded file is not a readable PDF") from exc
