"""Persistence operations for the extracted invoice contract."""

import json
import logging
from typing import Any

from .db import log_database_errors

logger = logging.getLogger(__name__)

def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def store_extraction(connection, extracted: dict[str, Any], *, source_filename: str | None = None,
                     source_path: str | None = None, job_id: str | None = None,
                     document_extraction: dict[str, Any] | None = None) -> int:
    """Store an extraction, then check historical SKUs, and return its ID."""
    invoices = extracted.get("invoices", [])
    item_count = sum(len(invoice.get("item_level", [])) for invoice in invoices)
    logger.info("Storing extracted document: invoices=%d items=%d", len(invoices), item_count)
    with log_database_errors("insert invoice and items"), connection.transaction():
        document = connection.execute(
            """INSERT INTO invoice_documents
               (source_filename, source_path, invoice_count, extraction, job_id)
               VALUES (%s, %s, %s, %s::jsonb, %s)
               RETURNING id""",
            (source_filename, source_path, len(invoices),
             _json(extracted if document_extraction is None else document_extraction), job_id),
        ).fetchone()
        document_id = document[0]

        for invoice_index, invoice in enumerate(invoices):
            order = invoice.get("order_level") or {}
            shipment = invoice.get("shipment") or {}
            stored_invoice = connection.execute(
                """INSERT INTO extracted_invoices
                   (document_id, invoice_index, invoice_number, invoice_date,
                    company_name, receiver_company, origin_country, export_country,
                    destination_country, order_data, shipment_data)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                   RETURNING id""",
                (
                    document_id, invoice_index, order.get("invoice_number"),
                    order.get("invoice_date") or shipment.get("invoice_date"),
                    order.get("company_name"), order.get("receiver_company"),
                    order.get("origin_country"), order.get("export_country"),
                    order.get("destination_country") or order.get("receiver_country"),
                    _json(order), _json(shipment),
                ),
            ).fetchone()
            invoice_id = stored_invoice[0]

            for item_index, item in enumerate(invoice.get("item_level", [])):
                connection.execute(
                    """INSERT INTO extracted_items
                       (invoice_id, item_index, sku_code, item_name, item_description,
                        product_description, simplified_description, country_of_manufacture,
                        coo, coe, hs_code, hts_code,
                        manufacturing_country_hts_code, destination_country_hts_code,
                        gross_value, number_of_units, unit_value, extended_value,
                        additional_fields, item_data)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                               %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)""",
                    (
                        invoice_id, item_index, item.get("sku_code"),
                        item.get("simplified_description") or item.get("product_description"),
                        item.get("product_description"), item.get("product_description"),
                        item.get("simplified_description"), item.get("country_of_manufacture"),
                        item.get("country_of_manufacture"), order.get("export_country"),
                        item.get("hs_code"),
                        item.get("destination_country_hts_code")
                        or item.get("manufacturing_country_hts_code"),
                        item.get("manufacturing_country_hts_code"),
                        item.get("destination_country_hts_code"),
                        item.get("gross_value"), item.get("number_of_units_for_this_sku"),
                        item.get("unit_value_for_this_sku"), item.get("extended_value_for_this_sku"),
                        _json(item.get("additional_fields") or []), _json(item),
                    ),
                )

            # Exclude the current document when checking for previous occurrences.
            for item_index, item in enumerate(invoice.get("item_level", [])):
                sku = item.get("sku_code")
                if not isinstance(sku, str) or not sku.strip():
                    continue
                exists = connection.execute(
                    """SELECT EXISTS (
                           SELECT 1
                           FROM extracted_items existing_item
                           JOIN extracted_invoices existing_invoice
                             ON existing_invoice.id = existing_item.invoice_id
                           WHERE existing_invoice.document_id <> %s
                             AND existing_item.sku_code = %s
                       )""",
                    (document_id, sku),
                ).fetchone()[0]
                connection.execute(
                    """UPDATE extracted_items
                       SET sku_exists_in_previous_documents = %s
                       WHERE invoice_id = %s AND item_index = %s""",
                    (bool(exists), invoice_id, item_index),
                )
    logger.info("Stored extracted document: document_id=%s invoices=%d items=%d",
                document_id, len(invoices), item_count)
    return document_id


def lookup_job_extraction(connection, job_id: str) -> dict[str, Any] | None:
    """Return the full saved extraction for a queued invoice job."""
    with log_database_errors("look up invoice job result"):
        row = connection.execute(
            "SELECT extraction FROM invoice_documents WHERE job_id = %s", (job_id,),
        ).fetchone()
    return row[0] if row is not None else None


def lookup_skus(connection, skus: set[str]) -> dict[str, dict[str, Any]]:
    """Return the most recent stored item for each SKU, if one exists."""
    matches = {}
    for sku in sorted({value.strip() for value in skus if isinstance(value, str) and value.strip()}):
        row = connection.execute(
            """SELECT existing_item.id, existing_item.item_data,
                      existing_item.sku_exists_in_previous_documents
               FROM extracted_items existing_item
               JOIN extracted_invoices existing_invoice
                 ON existing_invoice.id = existing_item.invoice_id
               JOIN invoice_documents existing_document
                 ON existing_document.id = existing_invoice.document_id
               WHERE existing_item.sku_code = %s
               ORDER BY existing_document.created_at DESC, existing_item.id DESC
               LIMIT 1""",
            (sku,),
        ).fetchone()
        if row:
            matches[sku] = {"id": row[0], "item_data": row[1],
                            "sku_exists_in_previous_documents": row[2]}
    logger.info("SKU lookup completed: requested=%d matched=%d", len(skus), len(matches))
    return matches
