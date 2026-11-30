from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    Field,
    PositiveInt,
    SecretStr,
    TypeAdapter,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

NonBlank = Annotated[str, Field(min_length=1)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    # Application
    app_name: NonBlank = "FormSaathi"
    app_version: str = Field(default="1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    environment: Literal["development", "test", "staging", "production"] = (
        "development"
    )
    debug: bool = False
    api_prefix: str = Field(
        default="/api/v1",
        pattern=r"^(/[A-Za-z0-9_-]+)+$",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # AWS
    aws_region: NonBlank = "ap-south-1"

    # AI Provider
    ai_provider: NonBlank = "none"
    ai_api_key: SecretStr | None = None
    ai_model: str = ""
    ai_json_mode: bool = True
    ai_base_url: AnyHttpUrl = AnyHttpUrl("https://api.openai.com/v1")
    ai_timeout_seconds: float = Field(default=45, gt=0, le=300)
    ai_connect_timeout_seconds: float = Field(default=10, gt=0, le=60)
    ai_response_timeout_seconds: float = Field(default=120, gt=0, le=600)
    ai_max_retries: int = Field(default=2, ge=0, le=3)
    ai_concurrent_requests: int = Field(default=1, ge=1, le=8)
    ai_max_output_tokens: int = Field(default=4096, ge=256, le=16384)
    ai_reasoning_effort: Literal["low", "medium", "high"] | None = None
    ai_temperature: float | None = Field(default=None, ge=0, le=2)
    ai_max_input_chars: int = Field(default=1000000, gt=0, le=5000000)
    ai_chunk_chars: int = Field(default=5000, ge=256, le=100000)

    # Document Upload
    max_upload_size_bytes: PositiveInt = 10 * 1024 * 1024
    allowed_file_types: set[Literal["pdf", "jpg", "jpeg", "png"]] = {
        "pdf",
        "jpg",
        "jpeg",
        "png",
    }
    document_storage_dir: Path = (
        Path(__file__).resolve().parents[1] / ".documents"
    )

    # OCR
    ocr_enabled: bool = True
    tesseract_executable: NonBlank = "tesseract"
    ocr_language: NonBlank = "eng"
    ocr_timeout_seconds: PositiveInt = 30
    pdf_text_min_chars: PositiveInt = 24
    pdf_max_pages: PositiveInt = 100
    ocr_dpi: PositiveInt = Field(default=180, le=600)
    max_image_pixels: PositiveInt = 20_000_000

    # CORS
    cors_origins: list[str] = Field(default_factory=list)

    # Supabase
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_bucket_name: str = "user-documents"

    @field_validator("cors_origins")
    @classmethod
    def validate_origins(cls, values: list[str]) -> list[str]:
        origins = []

        for value in values:
            url = TypeAdapter(AnyHttpUrl).validate_python(value)

            if (
                url.username
                or url.password
                or url.path != "/"
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "Expected an HTTP origin without credentials or path"
                )

            origins.append(str(url).rstrip("/"))

        return origins


settings = Settings()