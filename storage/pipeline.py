"""Standalone PDF-to-PostgreSQL item extraction pipeline.

This pipeline intentionally stops after invoice JSON extraction. It does not
run product identification, tariff retrieval, or classification.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

from AI.model import download_qwen, pipeline_lock
from AI.performance import timed_pipeline, timed_lock
from AI.utils import extract_doc, format_json, make_generator

from .db import connect, initialize_schema
from .repository import store_extraction


@timed_pipeline("postgres_item_pipeline")
def extract_and_store(pdf_path: str | Path, *, output_path: str | Path | None = None,
                      source_filename: str | None = None,
                      models: dict[str, Any] | None = None,
                      generate: Callable | None = None,
                      connection=None,
                      progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Extract invoice items from a PDF and save them to PostgreSQL.

    ``connection`` and ``generate`` can be injected for tests or an existing
    application transaction. When no connection is supplied, this function
    opens and closes its own PostgreSQL connection.
    """
    pdf = Path(pdf_path).expanduser().resolve()
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    report = progress or (lambda stage: None)
    owns_connection = connection is None
    db = connection or connect()

    def run(destination: Path) -> dict[str, Any]:
        report("loading_models")
        bundle = models if models is not None else {"qwen": download_qwen()}
        generator = generate or make_generator(**bundle["qwen"])
        extract_doc(pdf, destination, bundle.get("ocr"), progress=report)
        report("extracting_json")
        extracted = format_json(
            cleaned_text=(destination / "extracted_text.txt").read_text(encoding="utf-8"),
            layout_text=(destination / "layout_aware_text.txt").read_text(encoding="utf-8"),
            output_path=destination,
            generate=generator,
        )
        report("initializing_database")
        initialize_schema(db)
        report("storing_items")
        document_id = store_extraction(
            db, extracted, source_filename=source_filename or pdf.name,
            source_path=str(pdf),
        )
        report("completed")
        return {
            "document_id": document_id,
            "invoice_count": len(extracted["invoices"]),
            "item_count": sum(len(invoice["item_level"]) for invoice in extracted["invoices"]),
            "extraction": extracted,
        }

    try:
        with timed_lock(pipeline_lock(), "postgres_item_pipeline_lock_wait"):
            if output_path is None:
                with TemporaryDirectory(prefix="postgres_item_pipeline_") as folder:
                    return run(Path(folder))
            destination = Path(output_path).expanduser().resolve()
            destination.mkdir(parents=True, exist_ok=True)
            return run(destination)
    finally:
        if owns_connection:
            db.close()
