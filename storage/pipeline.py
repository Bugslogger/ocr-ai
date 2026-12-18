"""Standalone PDF-to-PostgreSQL item extraction pipeline.

This pipeline intentionally stops after invoice JSON extraction. It does not
run product identification, tariff retrieval, or classification.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
from copy import deepcopy
from contextlib import closing, nullcontext
import logging

from AI.model import download_qwen, pipeline_lock
from AI.performance import timed_pipeline, timed_lock
from AI.tariff import format_classified_item
from AI.utils import extract_doc, format_json, make_generator, save_json

from .db import connect, initialize_schema, log_database_errors
from .repository import lookup_skus, store_extraction

logger = logging.getLogger(__name__)


def _database_session(connection, *, create_if_missing):
    if connection is not None:
        return nullcontext(connection)
    return closing(connect(create_if_missing=create_if_missing))


def _extract_document(pdf: Path, destination: Path, *, models, generate, report):
    report("loading_models")
    from AI.model_config import QWEN_BACKEND
    bundle = models if models is not None else {}
    if generate is None and not bundle and QWEN_BACKEND == "transformers":
        bundle = {"qwen": download_qwen()}
    generator = generate if generate is not None else make_generator(**bundle.get("qwen", {}))
    extract_doc(pdf, destination, bundle.get("ocr"), progress=report)
    report("extracting_json")
    return format_json(
        cleaned_text=(destination / "extracted_text.txt").read_text(encoding="utf-8"),
        layout_text=(destination / "layout_aware_text.txt").read_text(encoding="utf-8"),
        output_path=destination,
        generate=generator,
    ), generator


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
    def run(destination: Path) -> dict[str, Any]:
        extracted, _ = _extract_document(pdf, destination, models=models, generate=generate, report=report)
        report("initializing_database")
        with _database_session(connection, create_if_missing=True) as db:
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

    with timed_lock(pipeline_lock(), "postgres_item_pipeline_lock_wait"):
        if output_path is None:
            with TemporaryDirectory(prefix="postgres_item_pipeline_") as folder:
                return run(Path(folder))
        destination = Path(output_path).expanduser().resolve()
        destination.mkdir(parents=True, exist_ok=True)
        return run(destination)


@timed_pipeline("postgres_lookup_pipeline")
def extract_lookup_classify_store(
    pdf_path: str | Path, *, output_path: str | Path | None = None,
    source_filename: str | None = None, models: dict[str, Any] | None = None,
    generate: Callable | None = None, connection=None, progress: Callable[[str], None] | None = None,
    catalog_path: str | Path | None = None, national_path: str | Path | None = None,
    backend: str = "catalog", notes: str | None = None, job_id: str | None = None,
    initialize_database: bool = True,
) -> dict[str, Any]:
    """Extract, classify SKU misses, and store results.

    The API disables initialization because its startup prepares the database.
    """
    pdf = Path(pdf_path).expanduser().resolve()
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    report = progress or (lambda stage: None)
    logger.info("Database-aware invoice pipeline started: pdf=%s backend=%s", pdf.name, backend)

    def run(destination: Path) -> dict[str, Any]:
        extracted, generator = _extract_document(
            pdf, destination, models=models, generate=generate, report=report)
        items = [
            item
            for invoice in extracted["invoices"]
            for item in invoice["item_level"]
        ]
        report("initializing_database" if initialize_database else "checking_skus")
        with _database_session(connection, create_if_missing=initialize_database) as db:
            if initialize_database:
                initialize_schema(db)
                report("checking_skus")
            with log_database_errors("look up SKUs"), db.transaction():
                cached = lookup_skus(db, {item.get("sku_code") for item in items})
        for item in items:
            sku = item.get("sku_code")
            if not isinstance(sku, str) or sku.strip() not in cached:
                continue
            if not any(isinstance(item.get(field), str) and item[field].strip()
                       for field in ("product_description", "simplified_description")):
                continue
            prior = cached[sku.strip()]["item_data"]
            # A previously unresolved SKU can be classified from this invoice's description.
            if not isinstance(prior, dict) or not format_classified_item(dict(prior), extracted=item).get("hs_code"):
                del cached[sku.strip()]
        cached_keys = set(cached)
        logger.info("Database SKU check: total_items=%d matched_skus=%d", len(items), len(cached))
        def is_cached(item: dict[str, Any]) -> bool:
            sku = item.get("sku_code")
            return isinstance(sku, str) and sku.strip() in cached_keys

        for invoice in extracted["invoices"]:
            for item in invoice["item_level"]:
                sku = item.get("sku_code")
                match = cached.get(sku.strip()) if isinstance(sku, str) else None
                if not match:
                    continue
                prior = match["item_data"] or {}
                # Return the complete previously stored item, not only its
                # classification fields. The current invoice still supplies
                # the surrounding invoice metadata.
                if isinstance(prior, dict):
                    descriptions = {
                        field: item[field] for field in ("product_description", "simplified_description")
                        if isinstance(item.get(field), str) and item[field].strip()
                        and not (isinstance(prior.get(field), str) and prior[field].strip())
                    }
                    item.update(prior)
                    item.update(descriptions)
                format_classified_item(item)
                item["database_match"] = {
                    "source": "postgresql", "item_id": match["id"],
                    "sku": sku, "reused_classification": True,
                }

        all_items_known = bool(items) and all(
            isinstance(item.get("sku_code"), str) and item.get("sku_code").strip() in cached_keys
            for item in items
        )
        if all_items_known:
            # No product model, tariff backend, or classification call is
            # needed when every item has a known exact SKU match.
            report("database_matches_complete")
            logger.info(
                "All invoice SKUs matched PostgreSQL; skipping AI classification "
                "and new-item insertion"
            )
            save_json(destination / "final_classification.json", extracted)
            result = extracted
        else:
            from AI.main import classify_parsed

            new_item_count = sum(1 for item in items if not is_cached(item))
            logger.info("New SKUs requiring AI HS/HTS classification: items=%d", new_item_count)
            report("classifying_new_items")
            result = classify_parsed(
                extracted, destination, catalog_path=catalog_path, national_path=national_path,
                backend=backend, generate=generator, progress=report, notes=notes,
                item_filter=lambda i, j, item, invoice: not is_cached(item),
            )

        document_id = None
        if not all_items_known or job_id is not None:
            # Keep the full job response in invoice_documents and index only new items.
            to_store = deepcopy(result)
            stored_item_count = 0
            for invoice in to_store["invoices"]:
                invoice["item_level"] = [item for item in invoice["item_level"] if not is_cached(item)]
                stored_item_count += len(invoice["item_level"])
            report("storing_items")
            logger.info("Persisting newly classified items: items=%d", stored_item_count)
            # Classification can take minutes. Open a fresh connection for the write.
            with _database_session(connection, create_if_missing=False) as db:
                document_id = store_extraction(
                    db, to_store, source_filename=source_filename or pdf.name, source_path=str(pdf),
                    job_id=job_id, document_extraction=result if job_id is not None else None,
                )
            logger.info("Database-aware invoice pipeline stored result: document_id=%s", document_id)
        report("completed")
        return {
            "document_id": document_id,
            "invoice_count": len(result["invoices"]),
            "item_count": sum(len(invoice["item_level"]) for invoice in result["invoices"]),
            "database_match_count": len(cached),
            "extraction": result,
        }

    try:
        with timed_lock(pipeline_lock(), "postgres_lookup_pipeline_lock_wait"):
            if output_path is None:
                with TemporaryDirectory(prefix="postgres_lookup_pipeline_") as folder:
                    return run(Path(folder))
            destination = Path(output_path).expanduser().resolve()
            destination.mkdir(parents=True, exist_ok=True)
            return run(destination)
    finally:
        logger.info("Database-aware invoice pipeline finished: pdf=%s", pdf.name)
