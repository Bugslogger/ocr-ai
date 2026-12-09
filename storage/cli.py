"""Command-line entry point for the PostgreSQL item pipeline."""

import argparse
import json
from pathlib import Path

from .pipeline import extract_and_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PDF invoice items into PostgreSQL")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, help="Keep OCR and extraction artifacts in this directory")
    args = parser.parse_args()
    result = extract_and_store(args.pdf, output_path=args.output, progress=print)
    print(json.dumps({key: result[key] for key in ("document_id", "invoice_count", "item_count")}, indent=2))


if __name__ == "__main__":
    main()
