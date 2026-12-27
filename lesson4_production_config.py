import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# --- Modular Nested Config Groups (Regular BaseModels) ---
class LLMConfig(BaseModel):
    # SecretStr masks the key as '**********' in logs, print(), and tracebacks
    api_key: SecretStr
    model_name: str = "gemini-2.5-flash"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class DuckDBConfig(BaseModel):
    db_path: Path = Path(":memory:")
    top_k: int = Field(default=5, ge=1, le=50)


# --- Root Application Settings (Reads OS Env & .env Automatically) ---
class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_",  # Reads AI_ENV, AI_LLM__*, AI_DUCKDB__*
        env_nested_delimiter="__",  # Maps AI_LLM__TEMPERATURE -> settings.llm.temperature
        env_file=".env",  # Loads local .env if present (silently skipped in prod)
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # Blank env vars fall back to defaults instead of crashing
        extra="ignore",  # Ignores unrelated keys sitting in a shared .env file
        hide_input_in_errors=True,  # Prevents bad config values from leaking in logs
    )

    env: Literal["dev", "staging", "prod"] = "dev"
    llm: LLMConfig
    duckdb: DuckDBConfig = Field(default_factory=DuckDBConfig)

    # Cross-field deployment guardrail: blocks unsafe prod misconfigurations at boot
    @model_validator(mode="after")
    def enforce_prod_guardrails(self) -> Self:
        if self.env == "prod":
            if str(self.duckdb.db_path) == ":memory:":
                raise ValueError(
                    "Production mode cannot use an in-memory DuckDB database"
                )
            if self.llm.temperature > 0.7:
                raise ValueError("Production LLM temperature cannot exceed 0.7")
        return self


@lru_cache
def get_settings() -> AppSettings:
    """Loads and validates settings ONCE, then reuses the cached singleton."""
    return AppSettings()


def _clear_test_env() -> None:
    """Helper to wipe temporary AI_* test variables cleanly between checks."""
    for key in list(os.environ):
        if key.startswith("AI_"):
            del os.environ[key]
    # get_settings.cache_clear()


if __name__ == "__main__":
    # 1️⃣ FAIL-FAST MISSING SECRET: Boot refuses to start without AI_LLM__API_KEY
    print("--- 1. Fail-Fast Missing Secret ---")
    _clear_test_env()
    try:
        # _env_file=None guarantees this test ignores any real .env file on disk
        AppSettings(_env_file=None)
    except ValidationError as e:
        print("✅ Blocked boot:", e.errors(include_input=False, include_url=False))

    # 2️⃣ NESTED ENV + SECRET MASKING + @lru_cache SINGLETON
    print("\n--- 2. Nested Env, Secret Masking & Singleton ---")
    os.environ["AI_ENV"] = "dev"
    os.environ["AI_LLM__API_KEY"] = "AIzaSy-FAKE-DEMO-KEY-12345"
    os.environ["AI_LLM__MODEL_NAME"] = "gemini-2.5-pro"
    os.environ["AI_LLM__TEMPERATURE"] = "0.4"
    os.environ["AI_DUCKDB__DB_PATH"] = "data/rag_store.duckdb"
    os.environ["AI_DUCKDB__TOP_K"] = "8"

    s1 = get_settings()
    s2 = get_settings()

    assert s1 is s2, "get_settings() should return the exact same cached instance!"
    assert "AIzaSy-FAKE-DEMO-KEY-12345" not in repr(s1), "Secret leaked in repr!"
    assert s1.duckdb.db_path == Path("data/rag_store.duckdb")
    assert s1.duckdb.top_k == 8

    print("✅ Safe print (masked):", s1)
    print("✅ Singleton cached?:", s1 is s2)
    print(
        "✅ Unmasked ONLY at SDK boundary:",
        s1.llm.api_key.get_secret_value()[:10] + "...",
    )

    # 3️⃣ PRIORITY OVERRIDE: Init kwargs beat OS environment variables (great for pytest!)
    print("\n--- 3. Priority Override (Init > OS Env) ---")
    test_cfg = AppSettings(env="staging")
    assert test_cfg.env == "staging"
    assert (
        test_cfg.llm.model_name == "gemini-2.5-pro"
    )  # Unspecified fields still come from OS env
    print(
        "✅ Overridden env:",
        test_cfg.env,
        "| Still read model from OS:",
        test_cfg.llm.model_name,
    )

    # 4️⃣ PROD GUARDRAILS: Blocks unsafe in-memory DB or high temperature in prod
    print("\n--- 4. Production Deployment Guardrails ---")
    os.environ["AI_ENV"] = "prod"
    os.environ["AI_DUCKDB__DB_PATH"] = ":memory:"
    try:
        AppSettings()
    except ValidationError as e:
        print(
            "✅ Blocked in-memory prod DB:",
            e.errors(include_input=False, include_url=False),
        )

    os.environ["AI_DUCKDB__DB_PATH"] = "data/prod.duckdb"
    os.environ["AI_LLM__TEMPERATURE"] = "1.2"
    try:
        AppSettings()
    except ValidationError as e:
        print(
            "✅ Blocked hot prod temperature:",
            e.errors(include_input=False, include_url=False),
        )

    _clear_test_env()
