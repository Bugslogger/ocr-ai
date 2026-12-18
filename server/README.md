# Invoice API

For shared external Qwen inference, see the [vLLM deployment guide](../deployment/vllm/README.md).
GPU status includes `configuration.qwen_backend` and `qwen_external_ready` (also in Swagger).
`loaded_models.qwen` reports only local model loading; it is false for external vLLM.
Invoice request/response and WebSocket contracts are unchanged.

## Socket.IO: multiple events on one connection

Connect a Socket.IO v4 client to the API origin with `path: "/socket.io"`. One connection supports `invoice:submit`, job lookup/subscription, progress/queue updates, final JSON, and GPU status. See the [complete Socket.IO guide](SOCKETIO_GUIDE.md) for event payloads and a working browser example. The older `/ws/...` endpoints use plain WebSocket protocols and remain available.


## Extraction requests and timeouts

`POST /api/v1/invoices/extract` now returns **202 with a background job ID by default** after receiving and validating the PDF. It does not keep the upload request open during model loading or inference. Existing clients expecting final invoice JSON in this response must handle the job workflow below, or explicitly opt into synchronous mode with `?wait=true` (which remains susceptible to proxy timeouts).

The server initializes the PostgreSQL schema once per API process at startup.
Invoice uploads and saved-result requests use short-lived connections to the
existing schema. Restart the API after changing its database settings.
The PostgreSQL-aware flow is enabled by default. Set
`INVOICE_DB_ENABLED=false` to disable it. When enabled, it extracts
the invoice JSON, checks each SKU against earlier stored items, reuses matching
HS/HTS data, classifies only new SKUs, stores the completed result, and returns
the JSON response. Database connection settings are documented in
[`storage/DATABASE_PIPELINE.md`](../storage/DATABASE_PIPELINE.md).

The response remains the normal invoice JSON. Items reused from PostgreSQL
include a `database_match` object containing `source: "postgresql"` and the
matched stored item ID. New items are classified and stored before the response
is returned. If every SKU matches PostgreSQL, the pipeline skips classification
and reuses the saved items. For every completed background job, PostgreSQL
stores the full result with its job ID, including any reused items.

```bash
curl -X POST http://localhost:8000/api/v1/invoices/extract \
  -F 'file=@invoice.pdf;type=application/pdf' \
  -F 'notes=Please verify the country of origin'
# Use the returned job_id:
curl http://localhost:8000/api/v1/invoices/jobs/JOB_ID
# Retrieve the invoice JSON saved in PostgreSQL:
curl http://localhost:8000/api/v1/invoices/jobs/JOB_ID/result
```

The saved result remains available after temporary job files are removed or the
API restarts. The result endpoint returns `404` until a result is saved. It
requires PostgreSQL to be enabled and applies to background jobs saved after
the feature is deployed.

For live progress, connect to `/ws/invoices/jobs/JOB_ID`. On completion, the job snapshot contains the extracted JSON in `result`. This change avoids holding an HTTP request open for inference; it does not speed up OCR or model execution, and upload/validation still take time. The existing `POST /api/v1/invoices/jobs` remains available with the same background behavior.


## Live invoice job progress over WebSocket

Upload a PDF with `POST /api/v1/invoices/jobs` (multipart field `file`, optional text field `notes`), then connect to:

```text
ws://localhost:8000/ws/invoices/jobs/<job_id>?interval=1
```

Use `wss://<your-host>/ws/invoices/jobs/<job_id>` for HTTPS deployments. This socket monitors the same full extraction job created by the upload API. Fetch its details at any time with `GET /api/v1/invoices/jobs/<job_id>`; REST and socket snapshots expose the same job fields.

Pass the upload form's status element to `extractInvoice`, for example `extractInvoice(file, document.getElementById("invoice-status"))` with a `<p id="invoice-status" role="status"></p>` in the form.

```javascript
async function extractInvoice(file, statusElement) {
  const body = new FormData();
  body.append("file", file);
  const response = await fetch("/api/v1/invoices/jobs", { method: "POST", body });
  if (!response.ok) throw new Error(await response.text());
  const accepted = await response.json();
  statusElement.textContent = accepted.stage_description;
  console.log("Job ID:", accepted.job_id);
  // Save this ID in application state so the user can reconnect later.
  const url = new URL(`/ws/invoices/jobs/${accepted.job_id}`, location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(url);
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.event === "error") {
      console.error(message.detail);
      return;
    }
    const job = message.job;
    statusElement.textContent = job.stage_description;
    console.log({
      jobId: job.job_id,
      status: job.status,
      processing: job.stage_description,
      estimatedPercent: job.progress_percent,
      queuePosition: job.queue_position,
    });
    if (message.event === "completed") console.log("Extracted JSON:", job.result);
    if (message.event === "failed") console.error(job.error);
  };
  socket.onerror = () => console.error("Connection error; reconnect using the saved job ID");
  return { jobId: accepted.job_id, socket };
}
```

Example event while waiting:

```json
{
  "event": "progress",
  "job": {
    "job_id": "0123456789abcdef0123456789abcdef",
    "status": "queued",
    "stage": "queued",
    "stage_description": "Waiting in the invoice queue (position 2)",
    "progress_percent": 0,
    "progress_is_estimate": true,
    "queue_position": 2,
    "filename": "invoice.pdf",
    "created_at": "2026-10-18T12:00:00Z",
    "updated_at": "2026-10-18T12:00:00Z",
    "result": null,
    "error": null
  }
}
```

- `queue_position`: `1` is the next waiting job; `2` means one waiting job is ahead, in addition to active jobs. `0` means an extraction worker has taken the job. Two workers process invoices concurrently by default. Terminal jobs use null. Position is also null if a queued job belongs to another process whose queue cannot be inspected.
- `progress_percent` is a **stage-based estimate**, not measured page/item completion or an elapsed-time prediction. It remains unchanged during a long stage. Stages use 0 (queued), 1 (starting), 10 (Qwen loading/reuse), 15 (native text checks), 18 (OCR loading when needed), 20 (OCR), 45 (text cleanup), 55 (JSON extraction), 60 (product identification), 70 (tariff setup), 75 (retrieval), 85 (classification), and 99 (finalization). Only saved success reaches 100. Failures retain the last recorded estimate.
- `stage` is the machine-readable stage; `stage_description` explains what is processing.
- The socket immediately sends the current snapshot and sends another at the selected interval (1–60 seconds, default 1). Intermediate stages shorter than that interval may be skipped. Repeated unchanged snapshots also keep the connection active.
- Events are `progress`, `completed`, or `failed`, each containing `job`. Terminal events include the final result/error and close normally with code `1000`.
- Unknown or invalid job IDs produce an `error` event with status `404` and close code `4404`. The stream accepts no client messages; unexpected messages close it with `1008`.
- Disconnecting only stops monitoring; extraction continues. Reconnect with the same job ID for a fresh snapshot or saved result. Server restarts still interrupt active work; this feature does not restart jobs automatically.
- Use one API worker per GPU. Queue position covers background invoice jobs in that process; explicit synchronous HTTP calls and old upload sockets do not have queue numbers. `POST /api/v1/invoices/extract` now uses this tracked background workflow by default, returning `202` with a job ID. Only `/api/v1/invoices/extract?wait=true` waits synchronously and returns no job ID.
- Authentication and job ownership checks are not implemented. A job ID is not a substitute for authenticated access control.


The server supports PDF uploads that return AI invoice JSON directly, plus the existing asynchronous OCR jobs and model-cache status endpoints. Python 3.11 or later is required by the server's existing `StrEnum` schemas.

For connection URLs, PDF upload messages, GPU events, and complete browser/Python clients, see the [WebSocket connection guide](WEBSOCKET_GUIDE.md).

## Docker

Use Docker Compose v2.24 or newer on a Linux x86-64 Docker host with the NVIDIA
Container Toolkit and an NVIDIA driver that supports CUDA 13.2. The image
installs the Python 3.12 dependencies from `deps.txt`. From the repository root,
build and start the API:

```bash
docker compose up --build -d --wait
curl --fail http://127.0.0.1:8000/api/v1/health
```

Compose reserves one GPU and uses the server's default of one invoice worker.
The API binds to `127.0.0.1:8000` by default. Models are downloaded on demand
and cached in a named volume. Job artifacts are stored in `./output` on the host.
The health endpoint checks the API process. To test both GPU frameworks without
downloading any models, run:

```bash
docker compose exec -T api python - <<'PY'
import torch
assert torch.ones(1, device="cuda:0").item() == 1
import paddle
paddle.set_device("gpu:0")
assert paddle.ones([1]).item() == 1
PY
```

Use an optional `.env` file in the repository root to set `OCR_PORT`,
`OCR_BIND_ADDRESS`, or application settings. The server defaults to Weaviate for
tariff lookup. Set `INVOICE_TARIFF_BACKEND=catalog` in `.env` to use the bundled
HS catalog without Weaviate. Add `HF_TOKEN` only if a configured model is private.

## Start the server

Install the AI and server dependencies from the repository root, using a CUDA-enabled environment for Qwen. PaddleOCR also uses GPU by default; see [OCR device settings](../AI/README.md#installation):

```bash
python -m pip install -r AI/requirements.txt -r server/requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

From another directory, supply the checkout path to Uvicorn:

```bash
uvicorn --app-dir /workspace server.app:app --host 0.0.0.0 --port 8000
```

Interactive API documentation is available at `http://localhost:8000/docs`. Importing the app does not load models or connect to the database. Qwen2.5-7B-Instruct-1M loads on the first full invoice request; PaddleOCR loads only for pages without usable embedded PDF text. Loaded models remain cached in that process. The default uses Qwen and mobile PaddleOCR on the first visible GPU. See [performance and memory settings](../AI/README.md#performance-and-memory-settings) for routing rules, device configuration, token limits, and stage timings. Use one worker per GPU unless memory is provisioned for multiple model copies.

Install dependencies with the same Python interpreter used to launch Uvicorn. For the existing `/workspace/server/venv` environment on the A100 host, use:

```bash
/workspace/server/venv/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
/workspace/server/venv/bin/python -m pip install -r /workspace/AI/requirements.txt -r /workspace/server/requirements.txt
/workspace/server/venv/bin/python -m uvicorn server.app:app --app-dir /workspace --host 0.0.0.0 --port 8000
```

The CUDA 12.8 wheels above use the matching versions in the [official PyTorch installation commands](https://pytorch.org/get-started/previous-versions/#v2100). Installing only the server requirements provides the HTTP framework; PDF validation, models, and database retrieval also require the AI requirements in that same environment. Restart Uvicorn after installing dependencies.

## nginx gateway timeouts

On this RunPod host, nginx listens on port `8001` and proxies to Uvicorn on port `8000`. A synchronous model download, cold model load, or invoice extraction can exceed nginx's default 60-second upstream read timeout. nginx then returns HTML `504 Gateway Time-out`, even though the worker may still be processing the request. This timeout measures the gap between reads from the upstream, not the total job duration. See the [nginx proxy timeout documentation](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_read_timeout).

The active API location now includes `/workspace/server/deploy/nginx-api.conf`. It preserves the host's WebSocket and forwarding headers, sets `proxy_read_timeout` and `proxy_send_timeout` to `3600s`, and disables interception of FastAPI errors. This keeps upstream error statuses and JSON bodies intact instead of routing them through the host's HTML error page. The include uses the forwarding and upgrade maps already defined in this host's nginx configuration.

For this host, the API proxy location is:

```nginx
location / {
    add_header Cache-Control no-cache;
    include /workspace/server/deploy/nginx-api.conf;
    proxy_pass http://localhost:8000;
}
```

Use this API include in place of `snippets/nginx-proxy.conf` for the API location; including both would duplicate some directives. Other proxy locations are unchanged. Validate and apply nginx changes using:

```bash
nginx -t
nginx -s reload
```

The original host configuration was backed up to `/etc/nginx/nginx.conf.invoice-api.bak`. Host nginx configuration may need to be reapplied when recreating the container. Any external proxy or client timeout must also allow the requested processing time; this local change does not configure an external gateway.

After a timed-out download, check `GET /api/v1/models/status` before starting it again: downloaded files remain in the cache. For streamed invoice progress and results, use `/ws/invoices/extract`. Invoice uploads now return a background job by default; the model download endpoint remains synchronous.

## Download and store the models

Model names and inference settings live in
[`AI/model_config.py`](../AI/model_config.py). This includes repository revisions,
OCR device and routing, Qwen precision, quantization, attention, and per-stage
generation budgets. Database settings remain in `AI/config.py`. See the
[model configuration reference](../AI/README.md#model-configuration) for each group.

For example, set environment overrides before starting the server:

```bash
export QWEN_MODEL_ID="Qwen/Qwen2.5-7B-Instruct-1M"
export QWEN_DEVICE="cuda:0"
export OCR_DEVICE="gpu:0"
bash scripts/run_server.sh --host 0.0.0.0 --port 8000
```

Restart after changing configuration. Already-loaded models remain cached until
the process exits; the download endpoint does not replace them in memory.

**`POST /api/v1/models/download`** downloads the three configured model repositories (OCR detection, OCR recognition, and Qwen) into the shared Hugging Face cache. It does not instantiate a tokenizer or model, import Torch, run inference, connect to Weaviate, or allocate GPU memory. Existing loaded models are left in memory unchanged.

```bash
curl -X POST http://localhost:8000/api/v1/models/download
```

No request body or PDF is required. The request waits until all three downloads finish, then returns `200` with their model IDs, resolved revisions, and absolute snapshot locations. For example (revision values abbreviated):

```json
{
  "models": [
    {
      "model_id": "PaddlePaddle/PP-OCRv5_mobile_det",
      "revision": "det-commit-hash",
      "location": "/workspace/.cache/huggingface/hub/models--PaddlePaddle--PP-OCRv5_mobile_det/snapshots/det-commit-hash"
    },
    {
      "model_id": "PaddlePaddle/en_PP-OCRv5_mobile_rec",
      "revision": "rec-commit-hash",
      "location": "/workspace/.cache/huggingface/hub/models--PaddlePaddle--en_PP-OCRv5_mobile_rec/snapshots/rec-commit-hash"
    },
    {
      "model_id": "Qwen/Qwen2.5-7B-Instruct-1M",
      "revision": "qwen-commit-hash",
      "location": "/workspace/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct-1M/snapshots/qwen-commit-hash"
    }
  ]
}
```

Repository defaults can be changed with `OCR_DET_MODEL_ID`, `OCR_REC_MODEL_ID`, and `QWEN_MODEL_ID`; optional `OCR_DET_MODEL_REVISION`, `OCR_REC_MODEL_REVISION`, and `QWEN_MODEL_REVISION` select branches, tags, or commits. The downloader and inference loaders share the same cache resolution: `HF_HUB_CACHE`, then `HUGGINGFACE_HUB_CACHE`, then `HF_HOME/hub`, then the standard XDG/home Hugging Face cache. Set environment variables before starting the server. `HF_TOKEN` is supported by the Hugging Face client if repository authentication is needed.

Downloads use Hugging Face's [`snapshot_download()`](https://huggingface.co/docs/huggingface_hub/guides/download#download-an-entire-repository) to store complete repositories, including weights, tokenizer files, configurations, and custom model code. Repeated calls reuse unchanged cached files, while checking the requested revision. Pin a commit revision to keep subsequent calls on the same snapshot. Downloading repository code does not execute it.

Use `GET /api/v1/models/status` to inspect cached configurations and weights, including Paddle inference configuration/weights and all Qwen shards listed in a weight index. The first invoice request still loads the cached weights into memory; later requests in the same server process reuse the loaded models. Cached files persist across server restarts. Allow enough HTTP client/proxy time for large downloads. A download failure returns `502` with a generic error and logs the exception on the server; completed files remain cached for a later retry.

## GPU availability and live usage

**`GET /api/v1/gpu/status`** reports CUDA availability, GPU usage, and the runtime configuration needed by the AI pipeline:

```bash
curl http://localhost:8000/api/v1/gpu/status
```

**`WS /ws/gpu?interval=2`** streams the same status as a `gpu_status` event. It sends the first sample as soon as available, then samples at the requested interval. `interval` is in seconds, defaults to `2`, and must be between `1` and `60`. Use the externally exposed hostname and `wss://` when connecting through HTTPS.

Browser client:

```javascript
const socket = new WebSocket("ws://localhost:8000/ws/gpu?interval=2");
socket.onmessage = ({data}) => {
  const message = JSON.parse(data);
  if (message.event === "gpu_status") {
    console.log(message.data.available, message.data.in_use);
    console.table(message.data.gpus);
    console.log(message.data.configuration);
  } else {
    console.error(message.detail);
  }
};
// Stop live monitoring when no longer needed:
// socket.close();
```

The event shape is `{"event":"gpu_status","data":{...}}`. `data` has the same schema as the HTTP response. The stream is receive-only; sending application messages closes it with code `1008`. WebSocket ping/pong frames are handled by the server transport. Closing the connection stops that subscriber's polling.

| Field | Meaning |
| --- | --- |
| `sampled_at` | UTC timestamp of this measurement |
| `available` | Whether PyTorch can access a CUDA device; null if the check failed |
| `in_use` | True when a monitored GPU has a compute process or positive GPU utilization |
| `active` | True when measured GPU utilization is above zero |
| `telemetry_available` | Whether NVIDIA driver telemetry queries completed |
| `gpus` | Per-device configuration, utilization, memory, temperature, power, and compute processes |
| `configuration` | Python/PyTorch versions, CUDA runtime and driver versions, visibility settings, BF16 hardware check, and model-loaded flags |
| `errors` | Diagnostics when runtime checks or driver metrics are unavailable |

Each device includes `index`, `uuid`, `name`, `driver_version`, `compute_capability`, `bf16_supported`, `total_memory_mib`, `used_memory_mib`, `free_memory_mib`, `gpu_utilization_percent`, `memory_utilization_percent`, `temperature_c`, `power_draw_w`, `active`, `in_use`, and `processes`. Memory amounts are in MiB, percentages are 0 to 100, temperature is Celsius, and power is watts. The memory-utilization percentage measures memory activity, not the fraction of allocated VRAM; use the memory sizes for VRAM occupancy.

A model can occupy GPU memory while `active=false`, so `in_use` may still be true. Driver-reserved memory alone is not treated as an active compute process. Unsupported measurements and unknown usage return null rather than a misleading zero/false. Process names may be null when host processes cannot be inspected from the container. Process IDs are NVIDIA driver-reported IDs and may belong to the host PID namespace.

`configuration.loaded_models.ocr` and `.qwen` describe objects cached in the API worker serving this request, not other processes. No model is loaded by monitoring. Multiple API workers each have their own model cache and one-second telemetry cache. Monitoring samples are taken on worker threads; subscribers share recent measurements instead of launching a separate monitoring process per connection.

`configuration.ocr_device` reports the configured Paddle device. `ocr_gpu_ready` is false for CPU OCR and null for GPU OCR, because PyTorch telemetry cannot establish Paddle runtime readiness. BF16 hardware capability remains informational and is no longer an OCR requirement. NVIDIA telemetry can expose physical devices hidden by `CUDA_VISIBLE_DEVICES`; PyTorch's device count and availability reflect the API process's CUDA visibility.

Telemetry uses the read-only [NVIDIA NVML Python bindings](https://docs.nvidia.com/deploy/nvidia-smi/index.html), provided by `nvidia-ml-py` in `server/requirements.txt`. Monitoring does not allocate GPU tensors, load models, or change GPU settings. The HTTP endpoint returns `200` with availability/diagnostics on CPU-only hosts or when the NVIDIA driver is unavailable. A missing or incompatible driver cannot provide utilization metrics. A cold initial request may take longer while importing PyTorch. Neither these responses nor the socket stream expose Hugging Face tokens or the full environment.

## Background invoice extraction behind Cloudflare

Use **`POST /api/v1/invoices/jobs`** for invoice uploads through the RunPod/Cloudflare proxy. It validates and stores the uploaded PDF, queues the full AI pipeline, and returns `202` without waiting for model loading or inference. The request body is the same multipart field `file` used by the synchronous endpoint.

```bash
curl -X POST http://localhost:8000/api/v1/invoices/jobs \
  -F "file=@invoice.pdf;type=application/pdf"
```

The response includes `job_id`, `status: "queued"`, `queue_position`, and `stage_description`. Display `stage_description` on upload acceptance and refresh it from later job snapshots. Position 1 is next to start when a worker is free. The `Location` response header gives the polling URL, and `Retry-After: 2` suggests waiting two seconds between checks.

Poll **`GET /api/v1/invoices/jobs/{job_id}`**:

```bash
curl http://localhost:8000/api/v1/invoices/jobs/YOUR_JOB_ID
```

| Status | Meaning |
| --- | --- |
| `queued` | Validated PDF is waiting for the background worker |
| `processing` | Pipeline is running; `stage` reports its current step |
| `succeeded` | `result.invoices` contains the complete extracted and classified invoice JSON |
| `failed` | `error` explains the failure; detailed pipeline exceptions are logged on the server |

A poll always returns `200` for an existing job, including failed jobs. Unknown IDs return `404`. Invalid uploads are rejected before acceptance with `413`, `415`, or `422`, using the same validation rules as the synchronous endpoint. Poll responses use `Cache-Control: no-store`.

Python client example:

```python
import time
import httpx

# Replace with your RunPod HTTPS hostname when calling from outside the pod.
base = "http://localhost:8000"
with httpx.Client(timeout=60) as client:
    with open("invoice.pdf", "rb") as pdf:
        response = client.post(base + "/api/v1/invoices/jobs",
                               files={"file": ("invoice.pdf", pdf, "application/pdf")})
    response.raise_for_status()
    poll_url = base + response.headers["location"]
    while True:
        response = client.get(poll_url)
        response.raise_for_status()
        job = response.json()
        if job["status"] == "succeeded":
            print(job["result"])
            break
        if job["status"] == "failed":
            raise RuntimeError(job["error"])
        print(job["stage_description"])
        time.sleep(2)
```

Background jobs use **two extraction workers by default** in one API process. Two invoices can process simultaneously; additional invoices wait in the FIFO queue until either worker is free. Set `INVOICE_WORKERS` to a positive integer before starting the API to change this limit (use `1` for serial processing). This applies to `/api/v1/invoices/jobs`, the default asynchronous `/api/v1/invoices/extract`, and Socket.IO invoice submissions. Closing an upload or polling connection does not cancel an accepted job.

You can also edit `INVOICE_WORKERS = 2` in `server/config.py` to choose the default worker count. The `INVOICE_WORKERS` environment variable overrides that file setting. For example, start four extraction workers with `INVOICE_WORKERS=4 server/venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1` from the repository root. Restart the API after changing the count.

Each extraction worker lazily loads and reuses its own Qwen and PaddleOCR model copies and inference locks. This allows real inference overlap without sharing mutable predictors. GPU memory must accommodate both model copies and both active invoices' generation caches. Cold model loading is serialized; once initialized, inference runs concurrently. MuPDF parsing/rendering remains protected by a short shared lock. Keep one Uvicorn process; `--workers 2` would create separate queues and double the configured extraction workers. Explicit synchronous requests and legacy direct-upload WebSockets retain their separate shared model bundle and do not use this queue.

Job metadata and final results are saved atomically under `INVOICE_JOB_DIR`, which defaults to `/workspace/output/invoice_jobs`. The uploaded PDF is deleted when processing finishes. Queued jobs save `extracted_text.txt` directly under `INVOICE_JOB_DIR/<job_id>/` after text extraction. This UTF-8 file contains only extracted text and remains available even if a later processing stage fails. After a successful final result is sent by HTTP polling, WebSocket, or Socket.IO, other artifacts and job metadata are deleted; `extracted_text.txt` is retained until manually removed. The initial `202` and progress messages do not trigger deletion. Failed jobs and successful results that have not been sent remain on disk. Cleanup never removes another job's directory.

Delivered job snapshots remain in process memory for polling and reconnects until the API restarts. When PostgreSQL is enabled, use `GET /api/v1/invoices/jobs/{job_id}/result` to retrieve the saved JSON after a restart. Synchronous extraction and direct upload WebSockets remove their temporary PDFs and pipeline artifacts when processing exits.

Run one API worker per GPU. Use the normal server command without `--reload` while processing invoices: a restart or automatic reload interrupts active/queued jobs. Interrupted jobs are marked failed when polled after their owner exits; they are not automatically resumed and must be submitted again. Successful results remain on disk until delivery. These full-pipeline jobs are separate from the older OCR-only `/api/v1/jobs` endpoints.

A Cloudflare **524** is an outer gateway timeout, separate from local nginx's **504**. The attached incident was an invoice extraction request that remained open through inference. Increasing the local nginx read timeout does not change Cloudflare's limit. [Cloudflare recommends status polling for long-running HTTP operations](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/cloudflare-5xx-errors/error-524/). Use `/api/v1/invoices/extract?wait=true` only for synchronous calls that fit the proxy/client timeout, or use `/ws/invoices/extract` for streamed progress.

## Upload an invoice and receive JSON

**`POST /api/v1/invoices/extract`** accepts `multipart/form-data` with one required field named `file` and one optional text field named `notes` (maximum 5,000 characters). Notes are retained on the invoice job response and added to the item description/search text used for HS/HTS retrieval. The filename must end in `.pdf`; the server also checks that the content is a readable, unencrypted PDF before invoking AI.

```bash
curl -X POST 'http://localhost:8000/api/v1/invoices/extract?wait=true' \
  -F "file=@/absolute/path/invoice.pdf;type=application/pdf" \
  -F "notes=Please verify the country of origin"
```

In Windows PowerShell, use `curl.exe` and your Windows PDF path. In Postman, choose **Body → form-data**, add a key named `file` with type **File**, select the PDF, and send the request. The `/docs` interface also provides an upload control for this endpoint.

The example explicitly opts in with `wait=true`. Without that option, the endpoint returns `202` with a job ID, `Location`, and `Retry-After` after upload validation; monitor `/ws/invoices/jobs/{job_id}` or GET the `Location` URL for the result. Existing clients expecting `200` and final JSON must add `?wait=true`, which can still time out. This synchronous HTTP request waits for the complete pipeline and can exceed an external gateway timeout. Prefer `/api/v1/invoices/jobs` through Cloudflare. Successful synchronous responses return status `200` and the AI result as a JSON object with `invoices`, rather than a job ID, file path, or encoded JSON string. For example, the response structure below abbreviates the extraction fields:

```json
{
  "invoices": [
    {
      "order_level": {
        "invoice_number": "INV-001",
        "receiver_country": "Finland",
        "total_amount": 20.0
      },
      "item_level": [
        {
          "sku_code": "CABLE-1",
          "product_description": "Insulated electric cable",
          "hs6_code": null,
          "destination_country_hts_code": null,
          "needs_review": true,
          "confidence": "LOW"
        }
      ],
      "shipment": {
        "invoice_number": "INV-001",
        "invoice_date": null,
        "currency": null
      }
    }
  ]
}
```

The actual response includes all extracted schema fields and classification metadata. Every invoice and item is included. A null tariff code is a successful, reviewable result when the product details or retrieved candidates do not support classification.

## Upload an invoice through WebSocket

Connect to **`ws://localhost:8000/ws/invoices/extract`**. Use `wss://` when the server is behind HTTPS. This endpoint runs the same `InvoiceProcessor` and full AI pipeline as the HTTP upload endpoint, including cached models, Weaviate configuration, validation, and temporary-file cleanup.

Each connection handles one PDF:

1. Send a JSON text message containing the filename, exact file size, and optional notes: `{"filename":"invoice.pdf","size":12345,"notes":"Industrial cable for machinery"}`. The size must be a positive integer within `INVOICE_MAX_UPLOAD_BYTES`.
2. Wait for `{"event":"ready","max_upload_bytes":26214400}`. If metadata is invalid, the server sends an error and closes the connection.
3. Send the PDF bytes in one or more **binary** messages. Use chunks such as 256 KiB to stay below the WebSocket server's per-message limit. Send exactly the declared byte count; no separate end marker or multipart encoding is needed.
4. Receive `{"event":"processing"}` followed by progress messages such as `{"event":"progress","stage":"running_ocr"}` and `{"event":"progress","stage":"extracting_json"}`.
5. Receive `{"event":"completed","result":{"invoices":[...]}}`. The `result` object has the same schema as the HTTP response. The server then closes normally with WebSocket code `1000`.

Pipeline stages include `loading_models`, `extracting_pdf_text`, `loading_ocr_model` and `running_ocr` when needed, `extracting_json`, `identifying_products`, `identifying_product`, `loading_tariff_index`, `retrieving_tariffs`, `classifying_items`, and `completed`. Native-only PDFs skip the OCR stages. Existing routes, event envelopes, output filenames, and invoice response fields are preserved. New stage names are additional progress values; clients should display their descriptions rather than requiring a fixed list. A `loading_models` progress message also occurs when the loader returns cached models; it does not mean model weights are reloaded. Processing runs in a worker thread while progress messages are sent on the event loop. The upload is spooled to disk above 1 MiB rather than keeping a complete large PDF in memory.

Python client example (install the client with `python -m pip install "websockets>=12"`):

```python
import json
from pathlib import Path
from websockets.sync.client import connect

pdf = Path("invoice.pdf")
with connect("ws://localhost:8000/ws/invoices/extract", max_size=None) as socket:
    socket.send(json.dumps({"filename": pdf.name, "size": pdf.stat().st_size}))
    ready = json.loads(socket.recv())
    if ready["event"] != "ready":
        raise RuntimeError(ready["detail"])
    with pdf.open("rb") as source:
        while chunk := source.read(256 * 1024):
            socket.send(chunk)
    for raw in socket:
        message = json.loads(raw)
        if message["event"] == "completed":
            print(json.dumps(message["result"], indent=2))
            break
        if message["event"] == "error":
            raise RuntimeError(message["detail"])
        print(message)
```

Browser clients follow the same protocol: send metadata using `JSON.stringify({filename: file.name, size: file.size})`, wait for `ready`, then send `await file.slice(start, end).arrayBuffer()` for each binary chunk. Parse incoming text messages as JSON and read `message.result` on `completed`.

WebSocket errors have the shape `{"event":"error","status":422,"detail":"..."}`. The `status` field uses the HTTP endpoint's error meanings: `413` for excessive size, `415` for a non-PDF filename, `422` for invalid metadata/content or a byte-count mismatch, and `502` for a failed pipeline or invalid AI response. These are JSON status values after the WebSocket handshake, not HTTP response codes. The server closes with `1009` for excessive size, `1008` for invalid input, and `1011` for a pipeline failure.

Disconnecting during upload discards the incomplete upload and does not invoke AI. A connection that sends fewer bytes than declared must send the remainder or disconnect; processing starts only when the exact size is received. An inference operation already running in a worker cannot be interrupted immediately by a client disconnect; cleanup occurs as that operation exits. Socket results are not stored for later polling.

## Request flow

```mermaid
sequenceDiagram
    participant Client
    participant API as Invoice upload route
    participant Service as Invoice processor
    participant AI as AI.main.doc_pipeline
    participant DB as Weaviate
    Client->>API: POST PDF as multipart field file
    API->>Service: Uploaded file stream
    Service->>Service: Limit size, save isolated PDF, validate pages
    Service->>AI: PDF path and temporary output directory
    AI->>AI: Load cached models, OCR, extract and validate JSON
    AI->>DB: Country filtered tariff candidate queries
    DB-->>AI: Candidates
    AI->>AI: Select and validate classifications
    AI-->>Service: Python dictionary containing all invoices
    Service->>Service: Delete uploaded PDF and intermediate artifacts
    Service-->>API: Result dictionary
    API-->>Client: 200 application/json
```

In Weaviate mode each invoice owns its database connection and closes it in a `finally` block. Blocking upload processing and inference run off the event loop, allowing async health and status routes to continue serving requests. Background extraction workers use independent model bundles and pipeline locks; direct synchronous and legacy upload-socket calls share the default bundle and lock.

`server/routes/invoices.py` defines the HTTP contract. `server/services/invoices.py` validates and stages the upload, then calls the shared `AI.main.doc_pipeline()`. User filenames are never used as storage paths. Each request owns a temporary directory that is removed on success and failure; uploaded PDFs and JSON artifacts are not retained by this endpoint. The existing path-based OCR jobs retain their own output files.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `INVOICE_TARIFF_BACKEND` | `weaviate` | Use the configured DB, or choose `catalog` |
| `INVOICE_JOB_DIR` | `/workspace/output/invoice_jobs` | Persisted full-pipeline job status and JSON results |
| `INVOICE_WORKERS` | `2` | Concurrent background extraction workers per API process; additional invoices wait in FIFO order |
| `INVOICE_MAX_UPLOAD_BYTES` | `26214400` | Maximum invoice file size, 25 MiB, checked while copying the parsed upload |
| `WEAVIATE_HOST` | `32.236.127.40` | HTTP and gRPC host |
| `WEAVIATE_HTTP_PORT` | `8080` | HTTP port |
| `WEAVIATE_GRPC_PORT` | `50051` | gRPC port |
| `WEAVIATE_HTTP_SECURE` | `false` | Enable HTTPS when true |
| `WEAVIATE_GRPC_SECURE` | `false` | Enable gRPC TLS when true |
| `HS_CATALOG_PATH` | Unset | Local HS CSV for catalog mode; otherwise downloaded at runtime |
| `NATIONAL_INDEX_PATH` | Unset | Optional national overlay JSON for catalog mode |

The Weaviate connection sends no API key. The existing country mapping API is used to resolve database country IDs. Its country labels include ISO suffixes and optional trade-bloc annotations, such as `Finland - FI (EU)`. Standard country entries are preferred over alternate tariff schedules. See [`AI/README.md`](../AI/README.md) for the collection schema, reference-data formats, model environment variables, and classification behavior.

Configure the HTTP client or reverse proxy to allow enough time for model loading and inference. The first request can also download model weights if they are not already cached. The direct upload endpoint does not create a background job or expose WebSocket progress.

## Errors

| Status | Meaning |
| --- | --- |
| `413` | PDF exceeds `INVOICE_MAX_UPLOAD_BYTES` |
| `415` | Uploaded filename is not a PDF filename |
| `422` | File is missing, empty, malformed, password protected, or has no readable pages |
| `502` | Model loading, OCR, extracted schema validation, database retrieval, or final response validation failed |

Errors return `{"detail": "..."}`. Pipeline failures are logged on the server; internal exception details are not returned to clients. Individual tariff-classification failures remain reviewable item results according to the AI pipeline contract.

## Existing endpoints

- `GET /api/v1/gpu/status` reports GPU availability, utilization, and runtime configuration.
- `WS /ws/gpu?interval=2` streams `gpu_status` events.
- `POST /api/v1/invoices/jobs` uploads a PDF, queues full extraction, and returns `202`.
- `GET /api/v1/invoices/jobs/{job_id}` returns progress and the final invoice JSON.
- `GET /api/v1/health`
- `GET /api/v1/models/status` checks local model directories and the Hugging Face cache without loading models.
- `POST /api/v1/models/download` downloads and stores all three model repositories without loading them into memory.
- `POST /api/v1/jobs` with `{"document_path": "/absolute/invoice.pdf"}` starts an asynchronous OCR-only job and returns `202` with a job ID.
- `GET /api/v1/jobs/{job_id}` returns OCR job status and output paths.
- `WS /ws/jobs/{job_id}` streams OCR job lifecycle and progress events.
- `WS /ws/invoices/extract` accepts a PDF upload and returns full AI invoice JSON with progress events.

## Tests

After installing the AI and server dependencies, install the HTTP test client and run both suites from the checkout root:

```bash
python -m pip install "httpx>=0.28,<1"
python -m unittest discover -s server/tests -v
python -m unittest discover -s AI/tests -v
```

API tests cover background acceptance before inference completes, progress polling, persisted results, interrupted workers, upload cleanup, GPU telemetry, configuration checks, CPU fallback, cached samples, and live socket events. They also exercise model download requests with mocked Hub downloads, Paddle inference files, partial weight-shard checks, native-only PDF extraction without OCR, multipart and WebSocket PDF uploads, progress events, chunked transfers, disconnect cleanup, PDF validation, the shared pipeline with fake models, multiple invoices, Weaviate backend selection, error responses, and the existing health/status routes. They do not require a GPU or live DB. A live end-to-end inference check requires downloaded model weights, a compatible CUDA runtime for Qwen, and a reachable configured retrieval backend. BF16 is optional: `QWEN_COMPUTE_DTYPE=auto` selects BF16 when available and FP16 otherwise; the current default is explicit BF16.
