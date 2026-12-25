"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for local execution and cloud deployment."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "local"
    app_name: str = "GenAI Context Gateway & Reference Agent"

    # Security / JWT
    jwt_secret_key: str = "dev-secret-key-change-in-production-32b"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # Model-agnostic LLM Gateway
    llm_provider: str = "mock"  # "mock" | "openai_compatible" | "bedrock"
    llm_model: str = "local-mock-llm"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = ""
    fallback_llm_provider: str = "mock"
    aws_region: str = "us-east-1"

    # Bedrock Guardrails (optional for AWS production)
    enable_bedrock_guardrails: bool = False
    bedrock_guardrail_id: str = ""
    bedrock_guardrail_version: str = "DRAFT"

    # Embeddings
    embedding_provider: str = "hashing"  # "hashing" | "sentence_transformers" | "bedrock"
    embedding_dim: int = 128

    # Storage & Observability
    data_dir: Path = Path("./data")
    trace_log_path: Path = Path("./data/traces.jsonl")
    enable_mlflow: bool = False
    mlflow_tracking_uri: str = "./mlruns"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
