# PostgreSQL Item Storage Pipeline

## Purpose

The `storage` package provides an independent pipeline for extracting invoice
items from PDFs and saving new classified items to PostgreSQL.

It reuses the existing OCR and invoice JSON extraction code and uses PostgreSQL
as an exact-SKU cache:

- Known SKU: retrieve the complete stored item and return it in the response.
- Unknown SKU: run product/HS/HTS classification, then persist the classified
  item after classification completes.
- Mixed invoice: return both cached and newly classified items; only new items
  are inserted, avoiding duplicate known-SKU rows.

## Processing flow

```text
PDF
  -> native PDF text extraction
  -> OCR fallback for scanned pages
  -> Qwen invoice JSON extraction
  -> PostgreSQL SKU lookup
  -> known items merged from DB / unknown items classified
  -> newly classified items persisted
  -> formatted JSON response
```

## Installation

Install the PostgreSQL driver from the repository root:

```powershell
python -m pip install -r storage/requirements.txt
```

The Docker dependency list also includes the driver through `deps.txt`.

## PostgreSQL setup

The connector automatically creates the configured database if it does not
exist. It connects to the administrative database in `POSTGRES_ADMIN_DB`
(default: `postgres`) to perform this operation. The PostgreSQL user must have
permission to create databases. Manual creation is also possible:

```sql
CREATE DATABASE "ocr-items";
```

Set the connection values in `storage/.env` before running the pipeline:

```dotenv
POSTGRES_HOST=zealfaith.cnra46qki8mv.ap-south-1.rds.amazonaws.com
POSTGRES_PORT=5432
POSTGRES_DB=ocr-items
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your-password
POSTGRES_ADMIN_DB=postgres
POSTGRES_SSLMODE=require
```

The connector reads `storage/.env` only. It does not use process environment
overrides or hardcoded database credentials. The database schema is created
automatically on the first successful run.

Connection attempts, successful connections, automatic database creation,
schema initialization, and failures are emitted through the `storage.db`
logger. Credentials are excluded from log messages.

## Command-line usage

Run the pipeline with:

```powershell
python -m storage.cli .\invoice.pdf
```

To retain OCR and extraction artifacts:

```powershell
python -m storage.cli .\invoice.pdf --output .\output\postgres_run
```

The command reports the generated document ID, invoice count, and item count.

## Python usage

```python
from storage import extract_and_store

result = extract_and_store(
    "invoice.pdf",
    output_path="output/postgres_run",
    progress=print,
)

print(result["document_id"])
print(result["item_count"])
```

The returned object contains:

```python
{
    "document_id": 1,
    "invoice_count": 2,
    "item_count": 8,
    "extraction": {"invoices": [...]},
}
```

For tests or an existing application connection, pass `connection=`. For model
tests, pass `models=` and/or `generate=` to avoid loading real models.

## Database tables

### `invoice_documents`

Stores one row per processed PDF and the complete extracted JSON document.

Important columns:

- `id` — generated document ID
- `source_filename` — original PDF filename
- `source_path` — resolved source path
- `invoice_count` — number of extracted invoices
- `extraction` — complete extraction as PostgreSQL `JSONB`
- `created_at` — insertion timestamp

### `extracted_invoices`

Stores invoice-level fields and links back to `invoice_documents`.

The full `order_level` and `shipment` objects are retained in `order_data` and
`shipment_data` JSONB columns.

### `extracted_items`

Stores one row for each item occurrence. Important columns include:

- `invoice_id`
- `item_index`
- `sku_code`
- `sku_exists_in_previous_documents` — whether the SKU occurred in an earlier stored document
- `item_name` — simplified description, falling back to product description
- `item_description` — original product description
- `product_description`
- `simplified_description`
- `country_of_manufacture`
- `coo` — country of origin/manufacture
- `coe` — invoice export country
- `hs_code`
- `hts_code` — destination HTS, falling back to manufacturing HTS
- `manufacturing_country_hts_code`
- `destination_country_hts_code`
- `gross_value`
- `number_of_units`
- `unit_value`
- `extended_value`
- `additional_fields`
- `item_data`

`item_data` preserves the complete original item JSON, including fields added by
future versions of the extraction or classification pipeline. Items are keyed
by invoice and position, so repeated SKUs are not merged.

The pipeline inserts the complete document and all item rows first. Only after
the insert completes does it check SKU values against earlier documents and
update `sku_exists_in_previous_documents`. This ensures SKU checking never
prevents an item from being stored.

## Example queries

List recently stored items:

```sql
SELECT id, sku_code, product_description, hs_code, created_at
FROM extracted_items
JOIN extracted_invoices ON extracted_invoices.id = extracted_items.invoice_id
JOIN invoice_documents ON invoice_documents.id = extracted_invoices.document_id
ORDER BY invoice_documents.created_at DESC, extracted_items.item_index;
```

Find items by a JSON field:

```sql
SELECT id, item_data->>'country_of_manufacture' AS country
FROM extracted_items
WHERE item_data->>'country_of_manufacture' = 'Germany';
```

Inspect additional printed fields:

```sql
SELECT id, additional_fields
FROM extracted_items
WHERE jsonb_array_length(additional_fields) > 0;
```

## Failure behavior

The item insert runs inside a database transaction. If invoice or item storage
fails, the transaction is rolled back and no partial document is committed.

OCR or model extraction failures occur before persistence and do not create a
database record. The pipeline owns and closes its connection when no connection
is supplied by the caller.

## Verification

Run the storage unit test with:

```powershell
python -m unittest storage.tests.test_repository -v
```

The test uses a fake connection and does not require a running PostgreSQL
server. A live integration test should be run separately against a disposable
local database.
