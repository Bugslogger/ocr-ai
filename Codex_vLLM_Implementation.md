# vLLM integration for OCR-AI

**Codex implementation brief | 17 December 2026**

Repository: https://github.com/Bugslogger/ocr-ai/tree/ocr/item-storage

## 1. Objective and scope

Implement a selectable vLLM inference backend for the existing invoice pipeline. Reduce JSON extraction latency and improve throughput for two concurrent invoice jobs on one NVIDIA A40 (48 GB VRAM), without intentionally reducing model capability or changing the public JSON contract.

- Retain `Qwen/Qwen2.5-14B-Instruct-1M`, BF16, greedy decoding and the same pinned model/tokenizer revision used for the baseline. Do not enable quantization or switch to a smaller model.
- Keep native PDF extraction, PaddleOCR PP-OCRv5 Mobile, layout artifacts, invoice extraction rules, schema validation, item storage, tariff retrieval/classification and API/WebSocket contracts intact.
- Make vLLM optional and retain Transformers as an explicitly selected rollback backend. Never automatically load Transformers on the same GPU while vLLM is resident.
- First benchmark the backend change in isolation. Only then evaluate sparse JSON, constrained decoding and input compaction separately. Do not remove required printed evidence or invoice items for speed.

### Current implementation (reviewed branch)

| File | Existing behavior / required integration |
|---|---|
| `AI/model_config.py` | Qwen 14B, BF16, 32,768 context, 4,096 output ceiling, 1,024 min output capacity, 2,048 safety margin; SDPA. |
| `AI/model.py` | Lazy Transformers loading; `model_context()` gives each worker its own model cache and locks. |
| `AI/utils.py` | `qwen_generate`, `make_generator`, `check_budget`, `_format_json_single`; JSON parsing, validation and one source-based retry. |
| `AI/main.py` | `doc_pipeline` currently loads Qwen before making a generator; also passes generator into classification. |
| `AI/extraction_chunks.py` | Chunk fallback, continuation detection and conflict checks. |
| `AI/schema.py` / `AI/prompt.py` | Model schema, origin evidence, nullable-field filling, extraction instructions. |
| `server/services/invoice_jobs.py` | Thread workers enter `model_context()`; job progress and state. |
| `server/services/gpu.py` | Local model-load status and GPU diagnostics; adapt for external inference readiness. |

Codex: inspect HEAD and working-tree changes before editing; this brief is based on the reviewed branch, not a guarantee that every local file is unchanged. Do not overwrite unrelated work.

## 2. Target architecture and deployment

```text
PDF -> native text / PaddleOCR -> layout-aware input
      -> generator interface -> shared local vLLM service
      -> existing parsing / validation / chunk merge
      -> existing product and tariff stages -> final JSON
```

Use one independent vLLM process and one model copy for all invoice workers. Keep the API process and Paddle dependencies separate from vLLM's PyTorch/CUDA dependencies. Run vLLM in a dedicated virtual environment or compatible container. Pin tested versions in a separate requirements/lock file; do not upgrade the application's entire environment. Verify driver, CUDA, Python, A40 compute capability and model support first. Qwen's model card recommends its custom vLLM implementation for very long contexts; validate the selected upstream release at the bounded context used here before choosing a fork.

### Suggested local launch (initial smoke test)

```bash
python3 -m venv .venv-vllm
source .venv-vllm/bin/activate
pip install --upgrade pip
pip install vllm  # pin the tested version before deployment
nvidia-smi
CUDA_VISIBLE_DEVICES=0 vllm serve \
  Qwen/Qwen2.5-14B-Instruct-1M \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 16384 --max-num-seqs 1 \
  --gpu-memory-utilization 0.80 \
  --enable-prefix-caching --generation-config vllm \
  --host 127.0.0.1 --port 8001
```

Use the same revision via `--revision` and `--tokenizer-revision` if pinned. Stop old Qwen GPU processes gracefully before launch; do not kill unrelated jobs. Persist model cache on the RunPod volume. Confirm `curl -fsS http://127.0.0.1:8001/health` and `/v1/models`, then send a small chat completion. For the initial smoke test set the client context to 16,384; do not deploy that lower limit as a silent replacement for 32,768. Increase to 32,768 and two sequences after testing memory and chunk behavior.

Memory budget: approximately 28–30 GB decimal for BF16 weights alone, plus KV cache, kernels, graph capture and PaddleOCR. A 0.80 utilization setting is a starting point, not a guaranteed allocation fit. Measure peak VRAM with OCR active. If necessary reduce context/concurrency temporarily, adjust allocation, use eager mode for debugging or put OCR on CPU as an explicit benchmark variant. Do not expose the unauthenticated service publicly; if separated into containers use a private network and API key, not public port forwarding.

## 3. Configuration and generator integration

Add configuration to `AI/model_config.py` (environment overrides, documented defaults). Keep existing settings and aliases intact.

| Environment variable | Suggested default / purpose |
|---|---|
| `QWEN_BACKEND` | `transformers` initially; `vllm` for opt-in |
| `VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` |
| `VLLM_API_KEY` | `EMPTY` locally; secret for protected deployments |
| `VLLM_MODEL_ID` | Existing Qwen model ID or explicit served alias |
| `VLLM_TIMEOUT_SECONDS` | 300, configurable |
| `VLLM_STRUCTURED_OUTPUT` | false initially; opt-in after parity |
| `QWEN_MAX_CONTEXT_TOKENS` | Match server limit (16,384 smoke / 32,768 target) |
| `QWEN_MAX_NEW_TOKENS` | Keep 4,096 initial baseline; tune only after measurement |
| `INVOICE_WORKERS` | 1 smoke; 2 after shared-service memory test |

Create `AI/vllm_backend.py` and a backend factory (or equivalent existing abstraction). Preserve the injectable callable `generate(messages, **kwargs)` and its `check_budget(messages, max_new_tokens)` hook. Use a shared HTTP client or thread-safe client lifecycle; no GPU model loading in client workers. Retain a CPU tokenizer with matching revision and exact chat template, or verify the server's tokenizer endpoint, for token accounting.

```python
# Illustrative request core; integrate with existing budget/error logic.
from openai import OpenAI

client = OpenAI(base_url=base_url, api_key=api_key,
                timeout=timeout_seconds, max_retries=0)
response = client.chat.completions.create(
    model=served_model,
    messages=messages,
    temperature=temperature,
    max_tokens=effective_output_tokens,
    stream=False,
)
choice = response.choices[0]
# Validate finish_reason, non-empty content and usage before returning.
```

- Reuse existing context-budget policy: count the rendered prompt, reserve configured output and safety margin; raise `ContextBudgetError` for oversized input, never truncate. Enforce the actual server context limit as well as the client limit.
- Map `finish_reason == "length"` to `OutputTokenLimitError` so existing chunk fallback works. Treat empty output, timeouts, connection errors, server errors and unexpected finish reasons explicitly; do not return fake empty JSON. Only classify a server context-length rejection as a budget error when confirmed.
- Keep the current generator injection behavior for tests and CLI. Refactor `doc_pipeline` so vLLM selection or injected generation bypasses `download_qwen()` entirely; inspect all other Qwen loaders/warmup endpoints and route them by backend. Paddle remains lazy. Route product identification and tariff-stage generation through the same selected generator; do not impose the invoice schema on these unrelated requests.
- Preserve worker-local state, per-job outputs, error propagation and OCR locks. Two workers must use the same vLLM endpoint; ensure no global generation lock serializes HTTP calls and no second Qwen copy is loaded. Account for separate Paddle worker memory, or explicitly share a protected OCR instance if needed.

## 4. Structured JSON and extraction safety

Phase A: keep existing prompt/schema and generation budget unchanged for backend parity. Phase B: introduce schema-constrained output for invoice extraction only. Use the exact active schema: normal `MODEL_INVOICE_SCHEMA` minus `metadata_only_fragments` and `extraction_warnings`, or `chunk_schema()` for chunks (including `continues_previous` and permitted empty item lists). Do not reconstruct the schema from prompt text.

Pass an optional schema through a backward-compatible generator interface. Update mocks and injected callers as needed, preserving compatibility with simple callable generators. The current vLLM server supports structured outputs; use the syntax supported by the pinned release. Example using OpenAI-compatible response format:

```python
response_format = {
    "type": "json_schema",
    "json_schema": {"name": "invoice_extraction",
                    "schema": active_schema, "strict": True},
}
# Add response_format only for invoice extraction calls.
```

Smoke-test nullable union types, optional properties, arrays and the chunk schema against the selected grammar backend. If unsupported, fail clearly or use the configured unconstrained vLLM mode with the same post-validation and bounded retry. Never silently relax the final schema. Grammar compliance does not ensure correct facts or item completeness.

Phase C (optional, separately benchmarked): allow omission of absent optional fields in the prompt. Existing `validate_invoice_schema()` fills nullable fields; verify this still works for both normal and chunk responses. Always emit `has_origin_evidence`; preserve required objects, all items and additional printed fields. Keep long keys initially; short aliases require a separate validated intermediate schema and are not part of this migration.

### Invariants to preserve

- Never infer an unprinted tariff code during extraction; SKU and HS/HTS are distinct. Preserve full printed codes and leading zeros, NZ check letters and customs qualifiers in appropriate fields.
- Keep shipper, receiver, destination, export and goods origin distinct; retain item-only origins and existing export fallback / receiver-name policies.
- Do not modify tariff classification, database/storage semantics, or final API schemas. Preserve all multi-page line items, fee items, amounts, evidence and `additional_fields`.
- Keep raw-response artifacts and invalid-response diagnostics already supported by the application. Do not log OCR text, invoices, API keys or full prompts to shared application logs.

## 5. Tests, benchmark and rollout

### Tests Codex must implement or update

| Area | Acceptance test |
|---|---|
| Backend selection | Default Transformers unchanged; vLLM branch never loads local Qwen; injected generator and CLI work. |
| Adapter | Mock HTTP success, usage, timeout, connection failure, 4xx/5xx, empty response, length finish and context rejection. |
| Budget | Exact/verified token counts, boundary cases, chunk fallback and no silent truncation. |
| Schema | Normal/chunk constraints, optional null filling, invalid JSON retry, no invoice schema in tariff calls. |
| Accuracy | Compare labelled ground truth for SKU, HS/HTS, country roles, quantities, prices, totals, line items and extras. |
| Concurrency | Two job IDs, overlapping inference, independent results/artifacts, one Qwen instance, no GPU OOM. |
| Operations | Readiness/status distinguishes external server from local model; secrets redacted; outage produces actionable job error. |

Use the existing `AI/tests/` and `server/tests/` suites. Run the relevant tests and full suite, e.g. `python -m pytest AI/tests server/tests -q` if dependencies permit. Include mocks so CI does not require GPU access. Do not claim GPU tests passed unless executed.

### Benchmark protocol

Use identical source OCR/layout, model revision, prompt, decoding settings and effective budget for Transformers and vLLM. Test 1–2-page, 5-page and 12-page documents; include unknown suppliers, mixed languages, merged columns, missing codes, multiple invoices, and many line items. Run warm and cold tests, then pairs of concurrent invoices. Use at least five warm repetitions per case where practical; report sample counts, p50/p95 as descriptive statistics, and failures.

Log per request: backend, prompt/completion tokens, elapsed time, finish reason, retry/chunk counts, GPU peak usage and run ID; record first-token latency only if actually measured (e.g. streaming benchmark). Existing `qwen_decode`, `qwen_generation`, context-budget and pipeline timings should remain comparable. HTTP wall time includes queue and prefill; label throughput metrics accordingly. Preserve per-job timing; separate JSON extraction from OCR and tariff classification.

Proposed targets (not guaranteed): at least 25% lower median warm JSON extraction time OR materially improved two-job throughput, with zero new critical field or item-completeness regressions on the labelled set, no OOM, and no increased failure rate. Report both single-job latency and pair throughput; do not declare success on speed alone.

### Rollout / rollback / deliverables

1. Capture baseline, introduce config and adapter, add mock tests. Keep Transformers default.
2. Smoke test vLLM at 16K / one sequence; then restore 32K target and test two workers. Verify no duplicate Qwen model, OCR headroom and real server readiness.
3. Compare results; enable constrained/sparse output only as separately measured changes. Switch `QWEN_BACKEND=vllm` only after acceptance. Roll back by stopping vLLM, selecting Transformers and restarting the application; keep the same API schema.
4. Deliver code diff, dependency pins, startup script or private Compose service, `.env.example` updates, README instructions, test results, benchmark table and unresolved limitations. Do not commit secrets, model weights, invoices, output artifacts or unrelated edits. Do not push/deploy without explicit approval.

### References

- Repository: https://github.com/Bugslogger/ocr-ai/tree/ocr/item-storage
- vLLM engine options: https://docs.vllm.ai/en/stable/configuration/engine_args/
- OpenAI-compatible server: https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/
- Structured outputs: https://docs.vllm.ai/en/stable/features/structured_outputs/
- Qwen model card: https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-1M

This is an implementation specification, not an applied patch or measured GPU benchmark. Validate installed versions and deployment feasibility on the target RunPod before production use.
