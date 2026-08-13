"""Configuration for the Cognitive Action Model.

Precedence, highest first: environment variables (``CAM_*``) → ``.env`` →
``config/default.yaml`` → the defaults declared here.

No path is hardcoded. Everything is derived from the installed package location and
can be overridden through the environment, so the service runs unchanged from a
checkout, a container or a site-packages install.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent


def _default_config_file() -> Path:
    return Path(os.environ.get("CAM_CONFIG_FILE", PROJECT_ROOT / "config" / "default.yaml"))


class ReasoningSettings(BaseModel):
    """The vision-language model that decides what happens and who acts."""

    model_id: str = "Qwen/Qwen3-VL-4B-Instruct"
    device: str = Field("auto", description="auto | cuda | cpu")
    quantization: str = Field("auto", description="auto | 4bit | 8bit | none")
    quantize_below_vram_gb: float = Field(
        12.0, description="auto-quantize when the GPU is smaller than this"
    )
    max_new_tokens_understanding: int = 700
    max_new_tokens_actions: int = 900
    understanding_timeout_s: float = 180.0
    actions_timeout_s: float = 180.0


class PerceptionSettings(BaseModel):
    """Open-vocabulary detection plus promptable segmentation."""

    grounding_model_id: str = "IDEA-Research/grounding-dino-base"
    segmentation_model_id: str = "facebook/sam2.1-hiera-large"
    box_threshold: float = 0.18
    text_threshold: float = 0.20
    max_detections: int = 16
    max_per_phrase: int = 6
    duplicate_iou: float = Field(0.85, description="above this two detections are the same region")
    speck_ratio: float = Field(
        0.2, description="drop an instance smaller than this fraction of its phrase's largest"
    )
    part_grid: int = Field(14, description="prompt-point grid resolution for part discovery")
    part_chunk: int = Field(8, description="points per SAM2 batch")
    part_min_area_ratio: float = 0.03
    part_max_area_ratio: float = 0.45
    part_overlap_iou: float = 0.25


class MotionSettings(BaseModel):
    """Geometric trajectory synthesis."""

    waypoints: int = Field(9, ge=3, le=41, description="points per manipulation phase")
    approach_standoff: float = Field(1.0, description="× reference scale, start of approach")
    retract_standoff: float = Field(0.9, description="× reference scale, end of retract")
    fold_lift: float = Field(0.28, description="bulge of the fold arc, × flap length")
    fold_foreshorten: float = Field(0.75, description="projected length of a folded part")
    degenerate_span_px: float = 20.0
    degenerate_span_ratio: float = Field(
        0.15, description="a real motion spans at least this fraction of its target"
    )
    grip_squeeze_ratio: float = 0.05
    grip_squeeze_max_px: float = 24.0


class ServerSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 7860
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_mb: int = 32
    warmup_on_start: bool = False
    sse_keepalive_s: float = 15.0


class Settings(BaseSettings):
    """Root settings object. Import via :func:`get_settings`."""

    model_config = SettingsConfigDict(
        env_prefix="CAM_",
        env_nested_delimiter="__",
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        yaml_file=_default_config_file(),
        protected_namespaces=(),
    )

    # identity
    service_name: str = "Cognitive Action Model"
    service_slug: str = "cognitive-action-model"

    # placement - all derived, all overridable
    project_root: Path = PROJECT_ROOT
    output_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "outputs")
    profiles_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "profiles")
    sample_image: Path | None = None
    model_cache_dir: Path | None = Field(
        None, description="sets HF_HOME/HUGGINGFACE_HUB_CACHE when given"
    )

    # behaviour
    embodiment: str = Field("aihand", description="profile name in profiles_dir")
    hf_token: str | None = None
    max_image_side: int = Field(1280, description="images are downscaled to this before inference")
    keep_runs: int = Field(50, description="runs retained in the in-memory registry")
    request_timeout_s: float = 30.0

    log_level: str = "INFO"
    log_json: bool = Field(False, description="machine-readable logs instead of rich output")
    log_hyperlinks: bool = Field(True, description="OSC-8 links to artefacts in the terminal")

    reasoning: ReasoningSettings = Field(default_factory=ReasoningSettings)
    perception: PerceptionSettings = Field(default_factory=PerceptionSettings)
    motion: MotionSettings = Field(default_factory=MotionSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    @field_validator("output_dir", "profiles_dir", "project_root", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("sample_image", mode="after")
    @classmethod
    def _usable_sample(cls, value: Path | None) -> Path | None:
        """An unset or blank env var must not resolve to the current directory."""
        if value is None or not str(value).strip() or str(value).strip() in {".", "./"}:
            return None
        resolved = value.expanduser()
        return resolved if resolved.is_file() else None

    @field_validator("hf_token", mode="after")
    @classmethod
    def _blank_token_is_none(cls, value: str | None) -> str | None:
        if not value or value.strip() in {"", "REPLACE_WITH_YOUR_HF_TOKEN"}:
            return None
        return value.strip()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Environment beats .env beats YAML beats defaults."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    # ------------------------------------------------------------------ helpers

    @property
    def profile_path(self) -> Path:
        return self.profiles_dir / f"{self.embodiment}.yaml"

    @property
    def runs_dir(self) -> Path:
        return self.output_dir / "runs"

    def apply_environment(self) -> None:
        """Export the settings other libraries read from the environment."""
        if self.model_cache_dir:
            cache = str(Path(self.model_cache_dir).expanduser())
            os.environ.setdefault("HF_HOME", cache)
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", cache)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    def ensure_directories(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    settings = Settings()
    settings.apply_environment()
    settings.ensure_directories()
    return settings


def reload_settings() -> Settings:
    """Drop the cache and re-read configuration (tests, config hot-reload)."""
    get_settings.cache_clear()
    return get_settings()
