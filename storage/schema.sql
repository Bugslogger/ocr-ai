CREATE TABLE IF NOT EXISTS invoice_documents (
    id BIGSERIAL PRIMARY KEY,
    job_id TEXT,
    source_filename TEXT,
    source_path TEXT,
    invoice_count INTEGER NOT NULL,
    extraction JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE invoice_documents ADD COLUMN IF NOT EXISTS job_id TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_invoice_documents_job_id ON invoice_documents (job_id);

CREATE TABLE IF NOT EXISTS extracted_invoices (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES invoice_documents(id) ON DELETE CASCADE,
    invoice_index INTEGER NOT NULL,
    invoice_number TEXT,
    invoice_date TEXT,
    company_name TEXT,
    receiver_company TEXT,
    origin_country TEXT,
    export_country TEXT,
    destination_country TEXT,
    order_data JSONB NOT NULL,
    shipment_data JSONB NOT NULL,
    UNIQUE(document_id, invoice_index)
);

CREATE TABLE IF NOT EXISTS extracted_items (
    id BIGSERIAL PRIMARY KEY,
    invoice_id BIGINT NOT NULL REFERENCES extracted_invoices(id) ON DELETE CASCADE,
    item_index INTEGER NOT NULL,
    sku_code TEXT,
    sku_exists_in_previous_documents BOOLEAN NOT NULL DEFAULT FALSE,
    item_name TEXT,
    item_description TEXT,
    product_description TEXT,
    simplified_description TEXT,
    country_of_manufacture TEXT,
    coo TEXT,
    coe TEXT,
    hs_code TEXT,
    hts_code TEXT,
    manufacturing_country_hts_code TEXT,
    destination_country_hts_code TEXT,
    gross_value NUMERIC,
    number_of_units NUMERIC,
    unit_value NUMERIC,
    extended_value NUMERIC,
    additional_fields JSONB NOT NULL DEFAULT '[]'::jsonb,
    item_data JSONB NOT NULL,
    UNIQUE(invoice_id, item_index)
);

ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS item_name TEXT;
ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS item_description TEXT;
ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS coo TEXT;
ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS coe TEXT;
ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS hts_code TEXT;
ALTER TABLE extracted_items ADD COLUMN IF NOT EXISTS sku_exists_in_previous_documents BOOLEAN NOT NULL DEFAULT FALSE;

CREATE INDEX IF NOT EXISTS idx_extracted_items_sku ON extracted_items (sku_code);
CREATE INDEX IF NOT EXISTS idx_extracted_items_hs_code ON extracted_items (hs_code);
CREATE INDEX IF NOT EXISTS idx_invoice_documents_created_at ON invoice_documents (created_at);
