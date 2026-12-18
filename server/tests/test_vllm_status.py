"""External readiness is independent of application PyTorch CUDA availability."""
from unittest import TestCase
from unittest.mock import Mock, patch

from server.services.gpu import GPUMonitor


class VLLMStatusTests(TestCase):
    def test_status_exposes_remote_readiness_without_loading_models(self):
        remote = Mock()
        remote.readiness.return_value = (True, "External service ready")
        with patch("AI.model_config.QWEN_BACKEND", "vllm"), patch(
                "AI.vllm_backend.get_generator", return_value=remote), patch(
                "server.services.gpu.read_runtime", return_value=({"python_version": "3.12", "cuda_available": False}, [])), patch(
                "server.services.gpu.read_telemetry", return_value={"available": False, "driver_cuda": None,
                                                                  "gpus": [], "errors": []}), patch(
                "AI.model.loaded_model_kinds", return_value=set()), patch("AI.model.download_qwen") as load:
            status = GPUMonitor().snapshot()
        self.assertEqual(status.configuration.qwen_backend, "vllm")
        self.assertTrue(status.configuration.qwen_external_ready)
        self.assertFalse(status.configuration.loaded_models["qwen"])
        load.assert_not_called()
