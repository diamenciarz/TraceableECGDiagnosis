from pathlib import Path

from pydantic import Field
from ecgpipeline.paths import (
    DOCUMENTS_ROOT,
    GRAPH_ROOT,
    REPO_ROOT,
    SAVE_SIGNAL_DIR,
    SIGNAL_DIR,
    resolve_repo_path,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    graph_root: Path = Field(
        default=GRAPH_ROOT, alias="GRAPH_ROOT"
    )
    documents_root: Path = Field(
        default=DOCUMENTS_ROOT, alias="DOCUMENTS_ROOT"
    )
    api_port: int = Field(
        default=8000, alias="API_PORT"
    )
    frontend_api_port: int = Field(default=5173, alias="FRONTEND_API_PORT")
    cors_allow_origins: str | None = Field(default=None, alias="CORS_ALLOW_ORIGINS")
    signal_root: Path = Field(
        default=SIGNAL_DIR, alias="ECG_SIGNAL_ROOT"
    )
    uploaded_signal_root: Path = Field(
        default=SAVE_SIGNAL_DIR, alias="UPLOADED_SIGNAL_ROOT"
    )
    signal_sampling_rate: int = Field(
        default=500,
        alias="SIGNAL_SAMPLING_RATE",
        ge=1,
    )
    datasets_max_upload_mb: int = Field(
        default=2048,
        alias="DATASETS_MAX_UPLOAD_MB",
        ge=0,
    )
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def graph_root_resolved(self) -> Path:
        return resolve_repo_path(self.graph_root, GRAPH_ROOT)

    @property
    def documents_root_resolved(self) -> Path:
        return resolve_repo_path(self.documents_root, DOCUMENTS_ROOT)

    @property
    def signal_root_resolved(self) -> Path:
        return resolve_repo_path(self.signal_root, SIGNAL_DIR)

    @property
    def uploaded_signal_root_resolved(self) -> Path:
        return resolve_repo_path(self.uploaded_signal_root, SAVE_SIGNAL_DIR)

    @property
    def cors_origins(self) -> list[str]:
        if self.cors_allow_origins:
            return [
                origin.strip()
                for origin in self.cors_allow_origins.split(",")
                if origin.strip()
            ]

        return [
            f"http://localhost:{self.frontend_api_port}",
        ]


settings = Settings()
