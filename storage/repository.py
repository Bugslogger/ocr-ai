"""Persistence operations for the extracted invoice contract."""

import json
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def store_extraction(connection, extracted: dict[str, Any], *, source_filename: str | None = None,
                     source_path: str | None = None) -> int:
    """Store one extraction atomically and return its document id."""
    invoices = extracted.get("invoices", [])
    with connection.transaction():
        document = connection.execute(
            """INSERT INTO invoice_documents
               (source_filename, source_path, invoice_count, extraction)
               VALUES (%s, %s, %s, %s::jsonb)
               RETURNING id""",
            (source_filename, source_path, len(invoices), _json(extracted)),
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
    return document_id
