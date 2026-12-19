"""Configuração lida do .env, com os valores do spec.md como padrão."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    embedding_model: str
    anthropic_api_key: str
    claude_model: str
    chunk_size: int
    chunk_overlap_percent: int
    top_k: int

    @property
    def chunk_overlap(self) -> int:
        return self.chunk_size * self.chunk_overlap_percent // 100


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env", override=True)

    def env(name: str, default: str = "") -> str:
        return os.getenv(name, "").strip() or default

    return Settings(
        openai_api_key=env("OPENAI_API_KEY"),
        embedding_model=env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        anthropic_api_key=env("ANTHROPIC_API_KEY"),
        claude_model=env("ANTHROPIC_MODEL", "claude-opus-5-5"),
        chunk_size=int(env("CHUNK_SIZE", "350")),
        chunk_overlap_percent=int(env("CHUNK_OVERLAP_PERCENT", "15")),
        top_k=int(env("TOP_K", "3")),
    )
