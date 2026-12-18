"""Shared, CPU-only HTTP inference against the separately deployed vLLM service."""
import atexit
from threading import Lock
from urllib.parse import urlsplit

import httpx

from .model_config import VLLM_CONFIG, Qruntime, GENERATION_DEFAULTS
from .performance import timed_pipeline, timed_stage
from .utils import ContextBudgetError, OutputTokenLimitError


class VLLMError(RuntimeError):
    """Actionable remote inference failure, without server bodies or secrets."""


class VLLMGenerator:
    def __init__(self, *, client=None, config=None):
        self.config = dict(VLLM_CONFIG if config is None else config)
        self.base_url = self.config["base_url"].rstrip("/")
        parsed = urlsplit(self.base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or not parsed.path.endswith("/v1")):
            raise ValueError("VLLM_BASE_URL must be an HTTP(S) URL ending in /v1 without credentials or query parameters")
        self.root_url = self.base_url[:-3]
        self.client = client or httpx.Client(
            headers={"Authorization": "Bearer " + self.config["api_key"]},
            timeout=self.config["timeout"], trust_env=False,
        )
        self.supports_invoice_schema = self.config["structured_output"]

    def close(self):
        self.client.close()

    def _request(self, method, url, **kwargs):
        try:
            response = self.client.request(method, url, **kwargs)
        except httpx.TimeoutException:
            raise VLLMError("vLLM request timed out; check service load or VLLM_TIMEOUT_SECONDS") from None
        except httpx.RequestError:
            raise VLLMError("Cannot reach vLLM; check the service and VLLM_BASE_URL. No local model fallback was attempted") from None
        if not response.is_success:
            # Never copy server messages into logs: they may echo invoice input.
            if response.status_code == 400:
                try:
                    message = response.json().get("error", {}).get("message", "").lower()
                except (ValueError, AttributeError):
                    message = ""
                if "maximum context length" in message and "tokens" in message:
                    raise ContextBudgetError("vLLM rejected the context length; split the input. No input was truncated")
            raise VLLMError(f"vLLM returned HTTP {response.status_code}; check service configuration, model and server logs")
        return response

    def _json(self, method, url, **kwargs):
        response = self._request(method, url, **kwargs)
        try:
            value = response.json()
        except ValueError:
            raise VLLMError("vLLM returned an invalid JSON envelope") from None
        if not isinstance(value, dict):
            raise VLLMError("vLLM returned an invalid response envelope")
        return value

    def _chat(self, messages):
        # Identical rendering options for /tokenize and /chat/completions.
        return {"model": self.config["model"], "messages": messages,
                "add_generation_prompt": True, "add_special_tokens": True,
                "chat_template_kwargs": {"enable_thinking": False}}

    def _budget(self, messages, max_new_tokens, *, reserve_full):
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("Qwen configured output budget must be positive")
        value = self._json("POST", self.root_url + "/tokenize", json=self._chat(messages))
        count, server_limit = value.get("count"), value.get("max_model_len")
        if type(count) is not int or count < 0 or type(server_limit) is not int or server_limit <= 0:
            raise VLLMError("vLLM /tokenize must return count and max_model_len; verify the pinned server version")
        limit = min(server_limit, Qruntime["max_context_tokens"])
        available = limit - count - Qruntime["context_safety_margin"]
        reserve = max(max_new_tokens, Qruntime["min_output_tokens"]) if reserve_full else Qruntime["min_output_tokens"]
        with timed_stage("extraction_context_budget" if reserve_full else "qwen_context_budget",
                         backend="vllm", input_tokens=count, context_limit=limit,
                         configured_output_tokens=max_new_tokens,
                         effective_output_tokens=max(0, min(max_new_tokens, available)),
                         safety_margin=Qruntime["context_safety_margin"]):
            if available < reserve:
                raise ContextBudgetError(
                    f"Extraction needs splitting: {count} input tokens, {reserve} reserved output tokens "
                    f"exceed context {limit} with safety margin {Qruntime['context_safety_margin']}. No input was truncated")
        return count, min(max_new_tokens, available)

    def check_budget(self, messages, max_new_tokens):
        self._budget(messages, max_new_tokens, reserve_full=True)

    @timed_pipeline("qwen_generation")
    def __call__(self, messages, max_new_tokens=None, temperature=None, *, schema=None):
        count, effective = self._budget(
            messages, GENERATION_DEFAULTS["max_new_tokens"] if max_new_tokens is None else max_new_tokens,
            reserve_full=False)
        payload = {**self._chat(messages), "max_tokens": effective,
                   "temperature": GENERATION_DEFAULTS["temperature"] if temperature is None else temperature,
                   "top_p": 1.0, "top_k": -1, "stream": False}
        if schema is not None and self.supports_invoice_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "invoice_extraction", "schema": schema, "strict": True}}
        with timed_stage("qwen_decode", backend="vllm", input_tokens=count,
                         effective_output_tokens=effective, timing_scope="http_queue_prefill_decode") as metrics:
            value = self._json("POST", self.base_url + "/chat/completions", json=payload)
            try:
                choice = value["choices"][0]
                finish = choice["finish_reason"]
                metrics["finish_reason"] = finish if finish in ("stop", "length") else "unexpected"
                if finish == "length":
                    raise OutputTokenLimitError("vLLM output reached the token limit; split the extraction")
                if finish != "stop":
                    raise VLLMError("vLLM returned an unexpected finish reason")
                content = choice["message"]["content"]
                usage = value["usage"]
                prompt_tokens, completion_tokens = usage["prompt_tokens"], usage["completion_tokens"]
                if (type(prompt_tokens) is not int or prompt_tokens != count
                        or type(completion_tokens) is not int or not 0 < completion_tokens <= effective):
                    raise VLLMError("vLLM token usage does not match the verified prompt/budget; check tokenizer configuration")
                if not isinstance(content, str) or not content.strip():
                    raise VLLMError("vLLM returned empty completion content")
                metrics.update(input_tokens=prompt_tokens, output_tokens=completion_tokens)
                return content.strip()
            except (KeyError, IndexError, TypeError):
                raise VLLMError("vLLM completion is missing choices, content or token usage") from None

    def readiness(self):
        try:
            self._request("GET", self.root_url + "/health", timeout=3)
            models = self._json("GET", self.base_url + "/models", timeout=3)
            if not isinstance(models.get("data"), list):
                raise VLLMError("vLLM /models returned an invalid model list")
            if not any(isinstance(row, dict) and row.get("id") == self.config["model"]
                       for row in models.get("data", [])):
                raise VLLMError("vLLM is healthy but VLLM_MODEL_ID is not served")
            return True, "External vLLM service is healthy and the configured model is served"
        except VLLMError as exc:
            return False, str(exc)


_generator = None
_lock = Lock()


def get_generator():
    global _generator
    with _lock:
        if _generator is None:
            _generator = VLLMGenerator()
            atexit.register(_generator.close)
        return _generator
