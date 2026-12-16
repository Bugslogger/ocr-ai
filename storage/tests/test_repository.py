import json
import unittest
from unittest.mock import patch

from storage.repository import store_extraction


class _Result:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return (self.value,)


class _Transaction:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeConnection:
    def __init__(self):
        self.calls = []
        self.next_id = 1

    def transaction(self):
        return _Transaction()

    def execute(self, query, params=None):
        self.calls.append((query, params))
        if "RETURNING id" in query:
            value = self.next_id
            self.next_id += 1
            return _Result(value)
        return _Result(None)


class RepositoryTests(unittest.TestCase):
    def test_insert_error_logs_operation_and_sqlstate_without_invoice_values(self):
        from psycopg.errors import NotNullViolation

        connection = FakeConnection()
        error = NotNullViolation("private invoice value")
        with (
            patch.object(connection, "execute", side_effect=error),
            self.assertLogs("storage.db", level="ERROR") as logs,
            self.assertRaises(NotNullViolation) as raised,
        ):
            store_extraction(connection, {"invoices": []})

        self.assertIs(raised.exception, error)
        self.assertEqual(logs.output, [
            "ERROR:storage.db:PostgreSQL operation failed: "
            "operation=insert invoice and items error_type=NotNullViolation sqlstate=23502"
        ])

    def test_items_are_stored_by_position_and_full_json_is_preserved(self):
        extraction = {
            "invoices": [{
                "order_level": {"invoice_number": "INV-1", "destination_country": "Germany",
                                 "export_country": "France"},
                "shipment": {"invoice_number": "INV-1"},
                "item_level": [
                    {"sku_code": "DUP", "product_description": "First", "simplified_description": "Cable",
                     "country_of_manufacture": "China", "destination_country_hts_code": "8544110000",
                     "gross_value": 1.5,
                     "additional_fields": [{"label": "Lot", "value": "A", "source_text": "Lot A", "page_number": 1}]},
                    {"sku_code": "DUP", "product_description": "Second", "gross_value": 2.5},
                ],
            }],
        }
        connection = FakeConnection()

        document_id = store_extraction(connection, extraction, source_filename="invoice.pdf")

        self.assertEqual(document_id, 1)
        item_inserts = [call for call in connection.calls if "INSERT INTO extracted_items" in call[0]]
        self.assertEqual(len(item_inserts), 2)
        self.assertEqual(item_inserts[0][1][1], 0)
        self.assertEqual(item_inserts[1][1][1], 1)
        self.assertEqual(item_inserts[0][1][3], "Cable")
        self.assertEqual(item_inserts[0][1][8], "China")
        self.assertEqual(item_inserts[0][1][9], "France")
        self.assertEqual(item_inserts[0][1][11], "8544110000")
        self.assertEqual(json.loads(item_inserts[0][1][-1])["product_description"], "First")
        self.assertEqual(json.loads(item_inserts[0][1][-2])[0]["label"], "Lot")


if __name__ == "__main__":
    unittest.main()
