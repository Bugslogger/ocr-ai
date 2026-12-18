"""Full PDF pipeline and CLI. Importing this module loads no models or database."""
from pathlib import Path
from uuid import uuid4
import argparse
import os

from .model import download_ocr, download_qwen, pipeline_lock
from .tariff import CatalogRetriever, WeaviateRetriever, needs_tariff_lookup
from .utils import (extract_doc, format_json, make_generator,
                    fetch_hts, update_invoice, save_json)
from .performance import timed_pipeline, timed_stage, timed_lock


def download_models(*, include_ocr=True):
    from .model_config import QWEN_BACKEND
    models = {"qwen": download_qwen()} if QWEN_BACKEND == "transformers" else {}
    if include_ocr:
        models["ocr"] = download_ocr()
    return models


def classify_parsed(parsed, destination, *, catalog_path=None, national_path=None,
                    backend="catalog", retriever=None, generate=None, progress=None,
                    notes=None, item_filter=None):
    """Classify an already extracted document, optionally restricting item positions."""
    report = progress or (lambda stage: None)
    connection = None
    try:
        selected = lambda i, j, item, invoice: item_filter is None or item_filter(i, j, item, invoice)
        missing_codes = any(
            selected(i, j, item, invoice) and needs_tariff_lookup(item, invoice["order_level"])
            for i, invoice in enumerate(parsed["invoices"])
            for j, item in enumerate(invoice["item_level"])
        )
        if missing_codes:
            report("identifying_products")
            from .product_pipeline import identify_products

            product_results = identify_products(
                parsed, destination / "product_identification.json", generate=generate,
                item_filter=selected,
                progress=lambda stage: report(stage) if stage != "completed" else None,
            )
            for product in product_results["products"]:
                item = parsed["invoices"][product["invoice_index"]]["item_level"][product["item_index"]]
                identification = product["identification"]
                item["product_identification"] = identification
                search_parts = []
                for value in (item.get("product_description"), item.get("simplified_description"),
                              identification.get("search_query"), notes):
                    if isinstance(value, str) and value.strip() and value.strip() not in search_parts:
                        search_parts.append(value.strip())
                item["classification_search_description"] = " | ".join(search_parts) or None
        if retriever is None and missing_codes:
            report("loading_tariff_index")
            with timed_stage("loading_tariff_index", backend=backend):
                if backend == "catalog":
                    retriever = CatalogRetriever.load(catalog_path or os.getenv("HS_CATALOG_PATH"),
                                                      national_path or os.getenv("NATIONAL_INDEX_PATH"))
                elif backend == "weaviate":
                    from .db_connect import connect_vdb
                    from .hs_pipeline import CatalogWeaviateRetriever
                    catalog = CatalogRetriever.load(
                        catalog_path or os.getenv("HS_CATALOG_PATH")
                        or Path(__file__).resolve().parents[1] / "harmonized-system.csv")
                    connection = connect_vdb()["weaviate_client"]
                    retriever = CatalogWeaviateRetriever(
                        catalog, WeaviateRetriever(connection, WeaviateRetriever.load_country_map()), generate, report)
                else:
                    raise ValueError(f"Unknown retrieval backend: {backend}")
        report("retrieving_tariffs")
        matches = fetch_hts(parsed, retriever, item_filter=selected)
        save_json(destination / "db_matches.json", matches)
        report("classifying_items")
        result = update_invoice(parsed, matches, generate, item_filter=selected, notes=notes)
        save_json(destination / "final_classification.json", result)
        report("completed")
        return result
    finally:
        if connection is not None:
            with timed_stage("closing_tariff_connection"):
                connection.close()


@timed_pipeline("invoice_pipeline")
def doc_pipeline(doc_path, output_path=None, *, catalog_path=None, national_path=None,
                 backend="catalog", models=None, retriever=None, generate=None,
                 progress=None, notes=None):
    """Process all invoices. Inject models/retriever/generate for controlled runs."""
    pdf = Path(doc_path).expanduser().resolve()
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    destination = Path(output_path or Path("output") / f"{pdf.stem}_{uuid4().hex}").expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda stage: None)
    # Serialize only calls sharing the same model bundle; workers own copies.
    with timed_lock(pipeline_lock(), "pipeline_lock_wait"):
        report("loading_models")
        models = models if models is not None else ({} if generate is not None else download_models(include_ocr=False))
        if generate is None:
            generate = make_generator(**models.get("qwen", {}))
        extract_doc(pdf, destination, models.get("ocr"), progress=report)
        extracted = (destination / "extracted_text.txt").read_text(encoding="utf-8")
        layout = (destination / "layout_aware_text.txt").read_text(encoding="utf-8")
        report("extracting_json")
        parsed = format_json(cleaned_text=extracted, layout_text=layout,
                             output_path=destination, generate=generate)
        return classify_parsed(parsed, destination, catalog_path=catalog_path,
                               national_path=national_path, backend=backend,
                               retriever=retriever, generate=generate,
                               progress=report, notes=notes)


hts_classification_pipeline = doc_pipeline


def main():
    parser = argparse.ArgumentParser(description="Extract invoice JSON and classify tariff candidates")
    parser.add_argument("document", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--catalog", type=Path, help="Local HS CSV; otherwise downloaded at runtime")
    parser.add_argument("--national-index", type=Path, help="JSON national tariff overlay")
    parser.add_argument("--backend", choices=("catalog", "weaviate"), default="catalog")
    args = parser.parse_args()
    # Resolve here so the CLI can always report the generated output location.
    output = args.output or Path("output") / f"{args.document.stem}_{uuid4().hex}"
    doc_pipeline(args.document, output, catalog_path=args.catalog, national_path=args.national_index,
                 backend=args.backend, progress=lambda stage: print(stage, flush=True))
    print(f"Saved {output.resolve() / 'final_classification.json'}")


if __name__ == "__main__":
    main()
