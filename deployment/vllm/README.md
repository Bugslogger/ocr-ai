# Optional shared vLLM inference

Transformers remains the default. The implementation preserves Qwen2.5-14B-Instruct-1M,
BF16, greedy decoding, the extraction prompt, database behavior and invoice JSON.
No quantization, sparse JSON or new input compaction is enabled by this migration.
The existing repository did not pin a Qwen revision: select the **baseline cached
snapshot commit**, and set `QWEN_MODEL_REVISION` identically for both backends.

## Installation and launch (Linux NVIDIA host)

The API client works on Windows, but the vLLM server should run on the Linux A40
host in an isolated environment. Do not install its requirements in the API/Paddle
environment. First record `nvidia-smi`, Python, driver/CUDA versions and GPU compute
capability. Validate compatibility with the chosen vLLM wheel on that host.

```bash
python3 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r deployment/vllm/requirements.txt
cp .env.example .env
# Edit .env: set the immutable baseline revision and QWEN_BACKEND=vllm.
set -a
source .env
set +a
# Initial smoke only: also set this limit in the API launch environment.
export QWEN_MAX_CONTEXT_TOKENS=16384
export VLLM_MAX_NUM_SEQS=1 INVOICE_WORKERS=1
PATH="$PWD/.venv-vllm/bin:$PATH" bash deployment/vllm/serve.sh
```

Before launch, gracefully stop your previous local Qwen API workers; do not run
Transformers beside vLLM on the same GPU. The script binds loopback only, uses
BF16, enables prefix caching, and fixes generation defaults with
`--generation-config vllm`. Persist `HF_HOME` on the RunPod volume. It defaults to
`/workspace/.cache/huggingface`. `VLLM_API_KEY` is passed through the environment.
If using separate containers, configure a private network and authentication;
the included loopback launcher deliberately does not publish an external port.

In a second shell, activate the **application** environment, source the same
configuration (including the smoke context override), and start the API as usual.
`scripts/run_server.sh` passes the root `.env` to Uvicorn automatically. If you
launch Uvicorn directly, pass `--env-file .env` or export the settings yourself.
PostgreSQL still uses only `storage/.env`.

Before loading weights, `serve.sh` checks whether the configured model is already
served on `VLLM_PORT`. It exits successfully when the model is already running.
For a new server, it selects the idle GPU with the most free memory unless
`CUDA_VISIBLE_DEVICES` is explicitly set. An occupied port with a different or
unverified service stops the launch.

```bash
curl -fsS "${VLLM_BASE_URL%/v1}/health"
curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" "$VLLM_BASE_URL/models"
python -c 'from AI.utils import make_generator; print(make_generator()([{"role":"user","content":"Reply with OK"}], max_new_tokens=32))'
```

The server dependency is pinned to **vLLM 0.13.0**, whose
[protocol](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/entrypoints/openai/protocol.py)
was checked for tokenization and schema response support. This is a candidate pin,
not a GPU-certified deployment or a complete transitive lock. After the GPU smoke
test, archive `pip freeze` from the dedicated environment alongside benchmark
results. Do not upgrade the application's Torch/Paddle environment.

If the stock engine rejects Qwen's dual-chunk attention with the
[`layer_idx` error](https://github.com/vllm-project/vllm/issues/33470), use a separate
local model directory for bounded-context invoice inference. Link the pinned
weights and tokenizer files into it, copy `config.json` without the
`dual_chunk_attention_config` key, and omit `sparse_attention_config.json`.
Point `VLLM_MODEL_PATH` at that directory and keep the original model ID as the
served alias. Use this dense-attention configuration at the tested context limit.

## Runtime behavior and configuration

| Setting | Default |
|---|---|
| `QWEN_BACKEND` | `transformers`; opt in with `vllm` |
| `VLLM_BASE_URL` | `http://127.0.0.1:8002/v1`; the default URL uses `VLLM_PORT` |
| `VLLM_PORT` | `8002`; update any explicit `VLLM_BASE_URL` when changing the local port |
| `VLLM_API_KEY` | `EMPTY` |
| `VLLM_MODEL_ID` | Qwen model ID; must match served alias |
| `VLLM_MODEL_PATH` | Optional local model directory; `VLLM_MODEL_ID` still controls the served alias |
| `VLLM_TIMEOUT_SECONDS` | 300 |
| `VLLM_STRUCTURED_OUTPUT` | false |
| `QWEN_MAX_CONTEXT_TOKENS` | 32768; match the server |
| `QWEN_MAX_NEW_TOKENS` | 4096 |
| `VLLM_MAX_NUM_SEQS` / `INVOICE_WORKERS` | 1 / 1; validate 2 / 2 next |
| `VLLM_GPU_MEMORY_UTILIZATION` | 0.80; measure with OCR active |

One shared HTTP connection pool serves all worker threads. No Qwen model or CPU
tokenizer is loaded in vLLM client workers. `/tokenize` renders the server's actual
chat template, reports token counts and the server limit; the smaller client/server
context limit wins. Completion usage must match that count. Full output reserve
is checked before invoice extraction; direct generation retains the existing
dynamic output budget. Inputs are never truncated. Tokenization adds HTTP overhead
and must be included in measurements.

`finish_reason=length` and confirmed context rejections use existing chunk fallback.
Timeouts, bad responses and outages produce sanitized errors without automatic
Transformers fallback. Existing classification review/error policies are retained.
Invoice-only structured output is optional; it uses the exact normal/chunk schema.
Product and tariff calls receive no invoice schema. Grammar errors fail explicitly;
there is no silent schema relaxation. Test nullable unions and both schemas on the
real server before enabling this switch.

Workers share one protected PaddleOCR instance per API process in vLLM mode.
OCR calls serialize, HTTP generation can overlap. Use one API process with two
invoice worker threads for the target deployment. Multiple API processes would
still duplicate Paddle instances. The GPU status endpoint/Swagger now includes
`configuration.qwen_backend`, `qwen_external_ready`, and a `vllm` health/model check.
`loaded_models.qwen` continues to mean a local model, not external readiness.
Model download/status endpoints still describe disk cache, not GPU residency.

## Benchmark and acceptance

Use the same saved `extracted_text.txt` and `layout_aware_text.txt` for both
backends to isolate JSON extraction. Use identical model revision, prompt and
context/output limits. Run the replay harness from the application environment:

```bash
python -m deployment.vllm.benchmark --text /private/case/extracted_text.txt \
  --layout /private/case/layout_aware_text.txt --expected /private/case/labelled.json \
  --output output/bench-transformers --repeats 5 --workers 1
# Stop local Qwen, launch vLLM, select it in a new application process; repeat.
python -m deployment.vllm.benchmark --text /private/case/extracted_text.txt \
  --layout /private/case/layout_aware_text.txt --expected /private/case/labelled.json \
  --output output/bench-vllm --repeats 5 --workers 2
```

The first batch is cold and excluded from warm percentiles. Here "cold" means first application request: Transformers model
loading is included, while vLLM server startup is measured separately. Do not use
these first-request values as a like-for-like service startup comparison. Each worker retains
its model context. Transformers two-worker tests intentionally reproduce two
local model copies: run only when memory allows, and record OOM as a failure.
The harness stores separate run artifacts, timing records, full equality against
the supplied labelled extraction JSON, item counts, warm p50/p95 and batch
throughput. Equality is a strict regression signal, not a substitute for manual
field accuracy review. Outputs contain invoice data; keep the ignored output
folder private. `qwen_decode` logs HTTP wall time including queue/prefill/decode,
not isolated GPU decoding. First-token latency is not measured. Sample peak GPU
memory externally with `nvidia-smi`/NVML, including OCR during full API runs.

Cover 1–2, 5 and 12 pages, unknown suppliers, mixed languages, merged columns,
missing codes, multiple invoices and hundreds of items. Compare SKU, tariff codes,
origin/export/destination roles, quantities, prices, totals and extra fields.
Then run full API jobs in concurrent pairs with OCR active and check independent
job IDs/artifacts. Restore 32768 context and test two sequences/workers before
target deployment; 16384 is only the explicit smoke configuration.

| Measurement | Transformers | vLLM |
|---|---|---|
| A40 cold/warm latency, p50/p95 | Not run | Not run |
| Concurrent pair throughput / peak VRAM | Not run | Not run |
| Labelled invoice accuracy | Not run | Not run |
| Structured grammar compatibility | N/A | Not run |

Accept only after no critical field/item regressions, no OOM or increased failures,
and at least 25% lower median warm extraction latency **or** materially improved
pair throughput. These are targets, not measured claims. Compare structured JSON
separately after unconstrained parity; sparse output remains out of scope.

Rollback: stop vLLM gracefully, set `QWEN_BACKEND=transformers`, restore baseline
context/revision settings and restart the application. No schema/database migration
is required. Nothing in this implementation deploys or pushes automatically.
