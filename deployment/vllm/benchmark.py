"""Replay identical saved extraction inputs; never benchmark with invented results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from threading import Barrier
from time import perf_counter

from AI.model import model_context, model_spec
from AI.model_config import QWEN_BACKEND, Qruntime, Qconfig, VLLM_CONFIG
from AI.performance import performance_run
from AI.utils import format_json, make_generator, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    # Refuse to overwrite previous private benchmark artifacts.
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.text.read_text(encoding="utf-8")
    layout = args.layout.read_text(encoding="utf-8") if args.layout else None
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    barrier = Barrier(args.workers)
    def run(run_id, generator):
        start = perf_counter()
        row = {"run_id": run_id}
        try:
            with performance_run("benchmark_json_extraction", run_id):
                if generator is None:
                    generator = make_generator()
                result = format_json(cleaned_text=source, layout_text=layout,
                                     output_path=args.output / run_id, generate=generator)
            row.update(success=True, exact_ground_truth_match=result == expected,
                       item_count=sum(len(i["item_level"]) for i in result["invoices"]))
        except Exception as exc:
            # No exception body: third-party errors can contain source text.
            row.update(success=False, error_type=type(exc).__name__)
        row["elapsed_seconds"] = perf_counter() - start
        row["started_seconds"] = start
        row["finished_seconds"] = perf_counter()
        return row, generator

    def run_worker(index):
        worker_rows = []
        with model_context():
            generator = None
            for batch in range(args.repeats + 1):
                # Full extraction may take minutes; waiting here is benchmark synchronization.
                barrier.wait()
                phase = "cold" if batch == 0 else "warm"
                row, generator = run(f"{phase}-{batch}-{index}", generator)
                worker_rows.append({**row, "phase": phase, "batch": batch})
        return worker_rows

    rows, batches = [], []
    with ThreadPoolExecutor(args.workers) as pool:
        for worker_rows in pool.map(run_worker, range(args.workers)):
            rows.extend(worker_rows)
    for batch in range(args.repeats + 1):
        current = [row for row in rows if row["batch"] == batch]
        elapsed = max(row["finished_seconds"] for row in current) - min(row["started_seconds"] for row in current)
        batches.append({"phase": current[0]["phase"], "elapsed_seconds": elapsed,
                        "successful_jobs_per_second": sum(r["success"] for r in current) / elapsed})
    warm = sorted(row["elapsed_seconds"] for row in rows if row["phase"] == "warm" and row["success"])
    percentile = lambda p: warm[max(0, math.ceil(p * len(warm)) - 1)] if warm else None
    save_json(args.output / "report.json", {
        "backend": QWEN_BACKEND, "model": model_spec("qwen"), "runtime": Qruntime,
        "generation": Qconfig, "structured_output": VLLM_CONFIG["structured_output"] if QWEN_BACKEND == "vllm" else False,
        "workers": args.workers, "warm_success_count": len(warm),
        "p50_seconds": percentile(.50), "p95_seconds": percentile(.95),
        "failure_count": sum(not row["success"] for row in rows),
        "gpu_peak_memory": "not measured; sample externally", "runs": rows, "batches": batches,
    })
    print(f"Benchmark report: {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
