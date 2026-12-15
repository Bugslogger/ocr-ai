import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from storage.pipeline import extract_lookup_classify_store


@unittest.skipUnless(os.getenv("OCR_TEST_POSTGRES_DSN"), "requires a PostgreSQL test database")
class PostgresPipelineTests(unittest.TestCase):
    def test_new_sku_is_committed_and_available_to_later_uploads(self):
        import psycopg
        from psycopg import sql

        schema = f"ocr_test_{uuid4().hex}"
        dsn = os.environ["OCR_TEST_POSTGRES_DSN"]
        with psycopg.connect(dsn, autocommit=True) as observer:
            observer.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            try:
                observer.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))

                def connect():
                    return psycopg.connect(dsn, options=f"-c search_path={schema}")

                def extract(*args, **kwargs):
                    return {"invoices": [{"item_level": [{"sku_code": "SKU-1"}]}]}, None

                with TemporaryDirectory() as folder:
                    pdf = Path(folder) / "invoice.pdf"
                    pdf.touch()
                    with (
                        patch("storage.pipeline.connect", side_effect=connect),
                        patch("storage.pipeline._extract_document", side_effect=extract),
                        patch("AI.main.classify_parsed", side_effect=lambda parsed, *args, **kwargs: parsed) as classify,
                    ):
                        first = extract_lookup_classify_store(pdf)
                        rows = observer.execute(
                            """SELECT d.id, item.sku_code
                               FROM invoice_documents d
                               JOIN extracted_invoices i ON i.document_id = d.id
                               JOIN extracted_items item ON item.invoice_id = i.id"""
                        ).fetchall()
                        self.assertEqual(rows, [(first["document_id"], "SKU-1")])

                        second = extract_lookup_classify_store(pdf)
                        self.assertIsNone(second["document_id"])
                        self.assertEqual(second["database_match_count"], 1)
                        classify.assert_called_once()
            finally:
                observer.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
