"""HTTP contract and integration tests; no GPU or model downloads required."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import Mock, patch

import httpx

from AI.vllm_backend import VLLMGenerator, VLLMError
from AI.utils import ContextBudgetError, OutputTokenLimitError, make_generator, _format_json_single


MESSAGES = [{"role": "user", "content": "test"}]
CONFIG = {"base_url": "http://localhost:8001/v1", "api_key": "secret",
          "model": "qwen", "timeout": 300, "structured_output": False}


def completion(content="{}", finish="stop", count=10):
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"prompt_tokens": count, "completion_tokens": 2}}


class VLLMTests(TestCase):
    def generator(self, response=None, *, config=None, count=10, limit=32768, handler=None):
        self.requests = []
        def handle(request):
            self.requests.append(request)
            if handler:
                return handler(request)
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"count": count, "max_model_len": limit})
            return httpx.Response(200, json=completion() if response is None else response)
        client = httpx.Client(transport=httpx.MockTransport(handle))
        self.addCleanup(client.close)
        return VLLMGenerator(client=client, config=config or CONFIG)

    def test_success_and_matching_template(self):
        gen = self.generator()
        self.assertEqual(gen(MESSAGES, max_new_tokens=4096), "{}")
        tokenize, chat = [json.loads(r.content) for r in self.requests]
        for key in ("messages", "model", "chat_template_kwargs", "add_special_tokens", "add_generation_prompt"):
            self.assertEqual(tokenize[key], chat[key])
        self.assertEqual(chat["temperature"], 0)
        self.assertNotIn("response_format", chat)
        self.assertNotIn("truncate_prompt_tokens", chat)

    def test_finish_empty_usage_and_malformed_errors(self):
        for response, error in [(completion(finish="length"), OutputTokenLimitError),
                                (completion(finish="tool_calls"), VLLMError),
                                (completion(content=" "), VLLMError),
                                (completion(count=11), VLLMError), ({}, VLLMError)]:
            with self.subTest(response=response), self.assertRaises(error):
                self.generator(response)(MESSAGES)

    def test_transport_errors_are_sanitized(self):
        for error in (httpx.ReadTimeout("secret invoice"), httpx.ConnectError("secret invoice")):
            def handle(request):
                raise error
            with self.subTest(error=type(error)), self.assertRaises(VLLMError) as caught:
                self.generator(handler=handle)(MESSAGES)
            self.assertNotIn("secret", str(caught.exception))

    def test_http_errors_and_confirmed_context_rejection(self):
        for status, message, error in [(401, "secret", VLLMError), (500, "secret", VLLMError),
                                       (400, "invalid schema", VLLMError),
                                       (400, "maximum context length is 100 tokens", ContextBudgetError)]:
            def handle(request):
                return httpx.Response(status, json={"error": {"message": message}})
            with self.subTest(status=status, message=message), self.assertRaises(error):
                self.generator(handler=handle)(MESSAGES)

    def test_server_and_client_context_boundaries(self):
        runtime = {"max_context_tokens": 100, "context_safety_margin": 10, "min_output_tokens": 5}
        with patch.dict("AI.vllm_backend.Qruntime", runtime):
            self.generator(count=70, limit=100).check_budget(MESSAGES, 20)
            with self.assertRaises(ContextBudgetError):
                self.generator(count=71, limit=100).check_budget(MESSAGES, 20)
            with self.assertRaises(ContextBudgetError):
                self.generator(count=70, limit=90).check_budget(MESSAGES, 20)
            with self.assertRaises(ContextBudgetError):
                self.generator(count=71, limit=1000).check_budget(MESSAGES, 20)
            with self.assertRaises(ValueError):
                self.generator()(MESSAGES, max_new_tokens=0)

    def test_schema_opt_in_only(self):
        schema = {"type": "object"}
        gen = self.generator(config={**CONFIG, "structured_output": True})
        gen(MESSAGES, schema=schema)
        self.assertEqual(json.loads(self.requests[-1].content)["response_format"]["json_schema"]["schema"], schema)
        gen(MESSAGES)
        self.assertNotIn("response_format", json.loads(self.requests[-1].content))

    def test_backend_selection_never_loads_qwen(self):
        with patch("AI.model_config.QWEN_BACKEND", "vllm"), patch("AI.model.download_qwen") as load:
            with patch("AI.vllm_backend.get_generator", return_value="remote"):
                self.assertEqual(make_generator(), "remote")
                from AI.main import download_models
                self.assertEqual(download_models(include_ocr=False), {})
            load.assert_not_called()

    def test_direct_local_load_is_blocked(self):
        from AI.model import download_qwen
        with patch("AI.model_config.QWEN_BACKEND", "vllm"), self.assertRaises(RuntimeError):
            download_qwen()

    def test_transformers_factory_retains_explicit_bundle(self):
        tokenizer, model = object(), object()
        with patch("AI.model_config.QWEN_BACKEND", "transformers"), patch(
                "AI.utils.qwen_generate", return_value="baseline") as generate, patch("AI.model.download_qwen") as load:
            self.assertEqual(make_generator(tokenizer, model)(MESSAGES), "baseline")
            generate.assert_called_once_with(MESSAGES, tokenizer, model)
            load.assert_not_called()

    def test_shared_service_factory_returns_one_client(self):
        from AI.vllm_backend import get_generator
        with patch("AI.vllm_backend._generator", None), patch("AI.vllm_backend.VLLMGenerator") as create, patch(
                "AI.vllm_backend.atexit.register"):
            self.assertIs(get_generator(), get_generator())
            create.assert_called_once()

    def test_benchmark_writes_independent_job_artifacts(self):
        from deployment.vllm.benchmark import main
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "text.txt").write_text("invoice", encoding="utf-8")
            expected = {"invoices": [{"item_level": [{"sku_code": "001"}]}]}
            (root / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
            def extract(**kwargs):
                from AI.utils import save_json
                save_json(kwargs["output_path"] / "extracted_invoice.json", expected)
                return deepcopy(expected)
            with patch("sys.argv", ["benchmark", "--text", str(root / "text.txt"),
                                    "--expected", str(root / "expected.json"), "--output", str(root / "output"),
                                    "--workers", "2", "--repeats", "2"]), patch(
                    "deployment.vllm.benchmark.make_generator", return_value=object()), patch(
                    "deployment.vllm.benchmark.format_json", side_effect=extract):
                main()
            report = json.loads((root / "output" / "report.json").read_text())
            self.assertEqual(report["warm_success_count"], 4)
            self.assertEqual(len(report["runs"]), 6)
            self.assertTrue(all(row["exact_ground_truth_match"] for row in report["runs"]))
            self.assertEqual(len(list((root / "output").glob("*/extracted_invoice.json"))), 6)

    def test_overlapping_calls_independent_results(self):
        barrier = Barrier(2)
        def handle(request):
            payload = json.loads(request.content)
            if request.url.path == "/tokenize":
                return httpx.Response(200, json={"count": 10, "max_model_len": 32768})
            barrier.wait(timeout=5)
            return httpx.Response(200, json=completion(payload["messages"][0]["content"]))
        gen = self.generator(handler=handle)
        from AI.model import model_context, pipeline_lock, ocr_lock
        def run(identifier):
            with model_context(), pipeline_lock():
                return gen([{"role": "user", "content": identifier}]), ocr_lock()
        with patch("AI.model_config.QWEN_BACKEND", "vllm"), ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run, ["job-a", "job-b"]))
        self.assertEqual([r[0] for r in results], ["job-a", "job-b"])
        self.assertIs(results[0][1], results[1][1])

    def test_readiness_checks_model_and_health(self):
        def handle(request):
            return httpx.Response(200, json={"data": [{"id": "qwen"}]})
        self.assertTrue(self.generator(handler=handle).readiness()[0])
        self.assertFalse(self.generator(response={"data": []}).readiness()[0])

    def test_injected_storage_generator_skips_loading(self):
        from storage.pipeline import _extract_document
        with TemporaryDirectory() as folder:
            destination = Path(folder)
            for name in ("extracted_text.txt", "layout_aware_text.txt"):
                (destination / name).write_text("test")
            gen = lambda messages: "{}"
            with patch("storage.pipeline.download_qwen") as load, patch("storage.pipeline.extract_doc"), patch(
                    "storage.pipeline.format_json", return_value={}) as formatter:
                _extract_document(Path("dummy.pdf"), destination, models=None, generate=gen, report=lambda _: None)
                load.assert_not_called()
                self.assertIs(formatter.call_args.kwargs["generate"], gen)

    def test_exact_normal_and_chunk_schemas_and_retry(self):
        from AI.schema import MODEL_INVOICE_SCHEMA
        from AI.extraction_chunks import chunk_schema
        expected = deepcopy(MODEL_INVOICE_SCHEMA)
        for key in ("metadata_only_fragments", "extraction_warnings"):
            expected["properties"].pop(key)
        for context, schema in [(None, expected), ({}, chunk_schema())]:
            gen = Mock(side_effect=["invalid", "{}"])
            gen.supports_invoice_schema = True
            with patch("AI.schema.validate_invoice_schema", return_value={"invoices": []}), patch(
                    "AI.extraction_chunks.validate_chunk", return_value={"invoices": []}):
                _format_json_single(cleaned_text="test", layout_text=None, system_prompt=None,
                                    generate=gen, chunk_context=context)
            self.assertEqual(gen.call_count, 2)
            for call in gen.call_args_list:
                self.assertEqual(call.kwargs["schema"], schema)

    def test_length_error_routes_to_chunk_fallback(self):
        from AI.utils import format_json
        gen = self.generator(completion(finish="length"))
        with patch("AI.extraction_chunks.extract_in_chunks", return_value={"invoices": []}) as chunks:
            self.assertEqual(format_json(cleaned_text="test", generate=gen), {"invoices": []})
            chunks.assert_called_once()
