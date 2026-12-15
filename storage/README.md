# PostgreSQL item storage pipeline

This is a separate database-aware pipeline. It reuses the existing
PDF/native-text/OCR and Qwen invoice extraction stages, uses exact SKU matches
from PostgreSQL, and classifies only items that are not already stored.

Install the database driver:

```powershell
python -m pip install -r storage/requirements.txt
```

Configure the database only in `storage/.env`:

```dotenv
POSTGRES_HOST=zealfaith.cnra46qki8mv.ap-south-1.rds.amazonaws.com
POSTGRES_PORT=5432
POSTGRES_DB=ocr-items
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your-password
POSTGRES_ADMIN_DB=postgres
POSTGRES_SSLMODE=require
```

The password must remain in `storage/.env`; this file is ignored by Git.

Database connection, database-creation, and schema-initialization events are
logged through the `storage.db` logger. Passwords are never written to logs.

If `ocr-items` does not exist, the connector creates it automatically using
the configured administrative database. The configured user must have
permission to create databases.

Run it from the repository root:

```powershell
python -m storage.cli .\invoice.pdf --output .\output\postgres_run
```

The schema is created automatically. `extracted_items` contains searchable
columns for SKU, item name, item description, HS/HTS code, COO, and COE, plus
`item_data` JSONB, which preserves every extracted field,
including future classification fields and `additional_fields`. Each occurrence
is addressed by `(invoice_id, item_index)`, so duplicate SKUs are retained.
After all rows are inserted, `sku_exists_in_previous_documents` is populated by
checking earlier stored documents. It excludes the current document, so repeated
SKUs inside the same invoice are not treated as historical matches.

The Python API is:

```python
from storage import extract_and_store

result = extract_and_store("invoice.pdf")
print(result["document_id"], result["item_count"])
```

`extract_and_store()` is the extraction-only API. The invoice upload API uses
the database-aware flow below, which calls the existing classification logic for
unknown SKUs.

## Database-aware upload flow

The API can use `extract_lookup_classify_store()` when
`INVOICE_DB_ENABLED=true`:

1. Extract the invoice into JSON.
2. Look up every SKU in previously stored documents.
3. Reuse stored item classification for matching SKUs.
4. If every SKU matches, skip classification. For background jobs, save the full
   result in `invoice_documents` with its job ID.
5. Run product identification and HS/HTS retrieval only for new SKUs in mixed/new invoices.
6. Add only newly classified items to `extracted_items`. The background job's
   document includes all line items in its saved JSON.
7. Return the final JSON response to the caller.

The normal behavior remains active when `INVOICE_DB_ENABLED=false`.
