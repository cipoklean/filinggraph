from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def _load_dotenv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def _get(name: str, local_env: dict[str, str], fallback_env: dict[str, str], default: str = "") -> str:
    return os.environ.get(name) or local_env.get(name) or fallback_env.get(name) or default


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_price_in_per_m: float
    llm_price_out_per_m: float

    judge_base_url: str
    judge_api_key: str
    judge_model: str
    judge_price_in_per_m: float
    judge_price_out_per_m: float

    hydradb_uri: str
    hydradb_auth_token: str
    hydradb_database: str
    hydradb_namespace: str

    llm_fallback_model: str = "qwen/qwen3.8-flash"
    llm_reasoning_effort: str = "none"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_context_chars: int = 30_000
    top_k_chunks: int = 6


def load_settings() -> Settings:
    local_env = _load_dotenv_file(ROOT_DIR / ".env")
    hermes_env = _load_dotenv_file(Path.home() / ".hermes" / ".env")

    token_file = ROOT_DIR / ".hydradb" / "auth-token"
    default_hydra_token = token_file.read_text(encoding="utf-8").strip() if token_file.is_file() else ""

    llm_base_url = _get("LLM_BASE_URL", local_env, hermes_env, "https://api.twigpine.com/v1")
    llm_api_key = os.environ.get("LLM_API_KEY") or local_env.get("LLM_API_KEY")
    if not llm_api_key:
        if "tokenlab.amd.com" in llm_base_url:
            llm_api_key = hermes_env.get("HERMES_CUSTOM_API_TOKENLAB_AMD_COM_API_KEY", "")
        else:
            llm_api_key = hermes_env.get("TWIGPINE_API_KEY", "")
    judge_api_key = (
        os.environ.get("JUDGE_API_KEY")
        or local_env.get("JUDGE_API_KEY")
        or hermes_env.get("TWIGPINE_API_KEY", "")
    )

    return Settings(
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=_get("LLM_MODEL", local_env, hermes_env, "deepseek/deepseek-v4.1-flash"),
        llm_price_in_per_m=float(_get("LLM_PRICE_IN_PER_M", local_env, hermes_env, "0.0612")),
        llm_price_out_per_m=float(_get("LLM_PRICE_OUT_PER_M", local_env, hermes_env, "0.6804")),
        llm_fallback_model=_get("LLM_FALLBACK_MODEL", local_env, hermes_env, "qwen/qwen3.8-flash"),
        llm_reasoning_effort=_get("LLM_REASONING_EFFORT", local_env, hermes_env, "none"),
        judge_base_url=_get("JUDGE_BASE_URL", local_env, hermes_env, "https://api.twigpine.com/v1"),
        judge_api_key=judge_api_key,
        judge_model=_get("JUDGE_MODEL", local_env, hermes_env, "z-ai/glm-5.3"),
        judge_price_in_per_m=float(_get("JUDGE_PRICE_IN_PER_M", local_env, hermes_env, "0.50")),
        judge_price_out_per_m=float(_get("JUDGE_PRICE_OUT_PER_M", local_env, hermes_env, "1.50")),
        hydradb_uri=_get("HYDRADB_URI", local_env, hermes_env, "bolt://127.0.0.1:17687"),
        hydradb_auth_token=_get("HYDRADB_AUTH_TOKEN", local_env, hermes_env, default_hydra_token),
        hydradb_database=_get("HYDRADB_DATABASE", local_env, hermes_env, "default"),
        hydradb_namespace=_get("HYDRADB_NAMESPACE", local_env, hermes_env, "filinggraph_re_v1"),
        embed_model=_get("EMBED_MODEL", local_env, hermes_env, "sentence-transformers/all-MiniLM-L6-v2"),
        max_context_chars=int(_get("MAX_CONTEXT_CHARS", local_env, hermes_env, "30000")),
        top_k_chunks=int(_get("TOP_K_CHUNKS", local_env, hermes_env, "6")),
    )
