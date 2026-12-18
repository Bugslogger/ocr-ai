from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from AI.schema import normalize_order_weight


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class OCRJobRequest(BaseModel):
    document_path: Path = Field(description="Absolute or project-relative PDF path.")
    output_path: Path | None = Field(default=None, description="Directory for OCR results.")


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    document_path: str


class JobDetail(JobResponse):
    updated_at: datetime
    result: dict[str, str] | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    status: str


class ModelStatus(BaseModel):
    model_id: str
    downloaded: bool
    location: str | None = None
    locations_checked: list[str]


class ModelsStatusResponse(BaseModel):
    all_downloaded: bool
    models: list[ModelStatus]


class DownloadedModel(BaseModel):
    model_id: str
    revision: str
    location: str


class ModelDownloadResponse(BaseModel):
    models: list[DownloadedModel]


class ExtractedInvoice(BaseModel):
    order_level: dict[str, Any]
    item_level: list[dict[str, Any]] = Field(
        min_length=1,
        description="National HTS codes require eight digits. Missing national codes can use a labeled HS fallback.",
    )
    shipment: dict[str, Any]
    _normalize_weight = field_validator("order_level")(normalize_order_weight)

    @field_validator("item_level")
    @classmethod
    def format_items(cls, items):
        from AI.tariff import format_classified_item

        return [format_classified_item(item) for item in items]


class MetadataOnlyFragment(BaseModel):
    order_level: dict[str, Any]
    shipment: dict[str, Any]
    source_chunks: list[int] = Field(min_length=1)
    source_pages: list[int] = Field(min_length=1)
    reason: str
    _normalize_weight = field_validator("order_level")(normalize_order_weight)


class InvoiceExtractionResponse(BaseModel):
    invoices: list[ExtractedInvoice] = Field(min_length=1)
    metadata_only_fragments: list[MetadataOnlyFragment] = Field(
        default_factory=list, exclude_if=lambda value: not value)
    extraction_warnings: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class InvoiceJobResponse(BaseModel):
    job_id: str
    status: JobStatus
    stage: str
    stage_description: str = ""
    progress_percent: int = Field(default=0, ge=0, le=100)
    progress_is_estimate: bool = True
    queue_position: int | None = Field(default=None, ge=0, description="1 = next waiting job, 0 = processing, null = terminal or unknown")
    filename: str
    notes: str | None = Field(
        default=None, max_length=5000,
        description="Optional user context used with item descriptions during HS/HTS retrieval.",
        exclude_if=lambda value: value is None,
    )
    created_at: datetime
    updated_at: datetime
    result: InvoiceExtractionResponse | None = None
    error: str | None = None


class InvoiceSocketUpload(BaseModel):
    filename: str = Field(min_length=1)
    size: int = Field(strict=True, gt=0, description="PDF file size in bytes")
    notes: str | None = Field(
        default=None, max_length=5000,
        description="Optional user context used with item descriptions during HS/HTS retrieval.",
    )


class GPUProcess(BaseModel):
    pid: int
    name: str | None = None
    used_memory_mib: float | None = None


class GPUDeviceStatus(BaseModel):
    index: int
    uuid: str
    name: str
    driver_version: str | None = None
    compute_capability: str | None = None
    bf16_supported: bool | None = None
    total_memory_mib: float | None = None
    used_memory_mib: float | None = None
    free_memory_mib: float | None = None
    gpu_utilization_percent: float | None = None
    memory_utilization_percent: float | None = None
    temperature_c: float | None = None
    power_draw_w: float | None = None
    active: bool | None = None
    in_use: bool | None = None
    compute_processes_available: bool = False
    processes: list[GPUProcess] = Field(default_factory=list)


class GPUConfigCheck(BaseModel):
    name: str
    passed: bool | None
    detail: str


class GPUConfiguration(BaseModel):
    qwen_backend: str = "transformers"
    qwen_external_ready: bool | None = None
    python_version: str
    torch_version: str | None = None
    cuda_runtime_version: str | None = None
    cuda_driver_version: str | None = None
    cuda_available: bool | None = None
    cuda_device_count: int | None = None
    cuda_visible_devices: str | None = None
    cuda_device_order: str | None = None
    bf16_hardware_supported: bool | None = None
    ocr_device: str = "gpu:0"
    ocr_gpu_ready: bool | None = None
    loaded_models: dict[str, bool]
    checks: list[GPUConfigCheck]


class GPUStatusResponse(BaseModel):
    sampled_at: datetime
    available: bool | None
    in_use: bool | None
    active: bool | None
    telemetry_available: bool
    configuration: GPUConfiguration
    gpus: list[GPUDeviceStatus]
    errors: list[str] = Field(default_factory=list)
