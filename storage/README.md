# PostgreSQL item storage pipeline

This is a separate pipeline from tariff classification. It reuses the existing
PDF/native-text/OCR and Qwen invoice extraction stages, then stores every
invoice and item in local PostgreSQL.

Install the database driver:

```powershell
python -m pip install -r storage/requirements.txt
```

Configure the local database with environment variables:

```powershell
$env:POSTGRES_HOST = "localhost"
$env:POSTGRES_PORT = "5432"
$env:POSTGRES_DB = "ocr_ai"
$env:POSTGRES_USER = "postgres"
$env:POSTGRES_PASSWORD = "your-password"
```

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

The pipeline does not run tariff lookup or modify the existing `AI.main` flow.
