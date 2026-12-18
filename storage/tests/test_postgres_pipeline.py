import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import MagicMock, call, patch
from uuid import uuid4

from storage.pipeline import extract_lookup_classify_store


class ConnectionLifetimeTests(unittest.TestCase):
    def test_large_invoice_opens_database_only_for_lookup_and_insert(self):
        read_db = MagicMock()
        write_db = MagicMock()
        read_db.execute.return_value.fetchall.return_value = []
        items = [{"sku_code": f"SKU-{i:04}"} for i in range(800)]

        def extract(*args, **kwargs):
            connect.assert_not_called()
            return {"invoices": [{"item_level": items}]}, None

        def classify(parsed, *args, **kwargs):
            read_db.close.assert_called_once()
            self.assertEqual(connect.call_count, 1)
            return parsed

        with TemporaryDirectory() as folder:
            pdf = Path(folder) / "invoice.pdf"
            pdf.touch()
            with (
                patch("storage.pipeline.connect", side_effect=[read_db, write_db]) as connect,
                patch("storage.pipeline._extract_document", side_effect=extract),
                patch("storage.pipeline.initialize_schema") as initialize,
                patch("AI.main.classify_parsed", side_effect=classify),
                patch("storage.pipeline.store_extraction", return_value=17) as store,
            ):
                result = extract_lookup_classify_store(pdf, initialize_database=False)

        self.assertEqual(result["item_count"], 800)
        self.assertEqual(result["document_id"], 17)
        initialize.assert_not_called()
        self.assertEqual(connect.call_args_list, [call(create_if_missing=False)] * 2)
        read_db.execute.assert_called_once()
        self.assertEqual(read_db.execute.call_args.args[1], ([item["sku_code"] for item in items],))
        self.assertIs(store.call_args.args[0], write_db)
        self.assertEqual(len(store.call_args.args[1]["invoices"][0]["item_level"]), 800)
        write_db.close.assert_called_once()

    def test_sku_with_no_cached_hs_is_classified_from_the_current_description(self):
        items = [{"sku_code": "SKU-1", "product_description": "Electric cable with connectors"}]
        extracted = {"invoices": [{"item_level": items}]}
        cached = {"SKU-1": {"id": 12, "item_data": {"hs_code": None, "hs6_code": None}}}

        def classify(parsed, destination, *, item_filter, **kwargs):
            self.assertTrue(item_filter(0, 0, items[0], parsed["invoices"][0]))
            items[0]["hs_code"] = "854442"
            return parsed

        with TemporaryDirectory() as folder:
            pdf = Path(folder) / "invoice.pdf"
            pdf.touch()
            with (
                patch("storage.pipeline._extract_document", return_value=(extracted, None)),
                patch("storage.pipeline.lookup_skus", return_value=cached),
                patch("AI.main.classify_parsed", side_effect=classify) as classify_parsed,
                patch("storage.pipeline.store_extraction", return_value=17),
            ):
                result = extract_lookup_classify_store(pdf, connection=MagicMock(), initialize_database=False)

        classify_parsed.assert_called_once()
        self.assertEqual(result["extraction"]["invoices"][0]["item_level"][0]["hs_code"], "854442")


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

                def connect(**kwargs):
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

                self._verify_saved_job_results(connect, observer)
            finally:
                observer.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

    def _verify_saved_job_results(self, connect, observer):
        import pymupdf
        from fastapi.testclient import TestClient

        from server.app import app
        from server.services.invoice_jobs import InvoiceJobService
        from storage.db import initialize_schema

        def extract(*args, **kwargs):
            return {"invoices": [{
                "order_level": {}, "shipment": {},
                "item_level": [{"sku_code": "SKU-1"}, {"sku_code": "SKU-2"}],
            }]}, None

        with pymupdf.open() as document:
            document.new_page()
            pdf = document.tobytes()

        # Simulate a database created before invoice documents had a job ID.
        observer.execute("ALTER TABLE invoice_documents DROP COLUMN job_id")
        with TemporaryDirectory() as folder:
            jobs = InvoiceJobService(root=Path(folder) / "worker")
            with (
                patch.dict(os.environ, {"INVOICE_DB_ENABLED": "true"}),
                patch("storage.db.connect", side_effect=connect),
                patch("storage.db.initialize_schema", wraps=initialize_schema) as startup_initialize,
                patch("storage.pipeline.connect", side_effect=connect),
                patch("storage.pipeline._extract_document", side_effect=extract),
                patch("AI.main.classify_parsed", side_effect=lambda parsed, *args, **kwargs: parsed) as classify,
                patch("server.routes.invoices.invoice_jobs", jobs),
                TestClient(app) as client,
            ):
                self.assertEqual(client.get(f"/api/v1/invoices/jobs/{uuid4().hex}/result").status_code, 404)
                for cached_items in (1, 2):
                    submitted = client.post("/api/v1/invoices/jobs", files={"file": ("invoice.pdf", pdf)})
                    self.assertEqual(submitted.status_code, 202)
                    job_id = submitted.json()["job_id"]
                    path = f"/api/v1/invoices/jobs/{job_id}"

                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        job = client.get(path).json()
                        if job["status"] in {"succeeded", "failed"}:
                            break
                        time.sleep(0.01)
                    self.assertEqual(job["status"], "succeeded", job)

                    fresh_jobs = InvoiceJobService(root=Path(folder) / "fresh")
                    with patch("server.routes.invoices.invoice_jobs", fresh_jobs):
                        saved = client.get(f"{path}/result")
                    self.assertEqual(saved.status_code, 200)
                    self.assertEqual(saved.headers["Cache-Control"], "no-store")
                    self.assertEqual(saved.json(), job["result"])
                    items = saved.json()["invoices"][0]["item_level"]
                    self.assertEqual(sum("database_match" in item for item in items), cached_items)
                    row = observer.execute(
                        "SELECT extraction FROM invoice_documents WHERE job_id = %s", (job_id,),
                    ).fetchone()
                    self.assertEqual(row[0], saved.json())
                classify.assert_called_once()
                startup_initialize.assert_called_once()
                count = observer.execute("SELECT COUNT(*) FROM extracted_items").fetchone()[0]
                self.assertEqual(count, 2)
