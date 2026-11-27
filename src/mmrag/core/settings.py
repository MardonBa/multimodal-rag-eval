"""Runtime settings from environment variables (optionally loaded from a `.env` file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_DATABASE_URL = "postgresql+psycopg://mmrag:mmrag@localhost:54329/mmrag"

# Optional API keys. Components needing a missing key skip with a clear message.
OPTIONAL_API_KEYS: dict[str, str] = {
    "OPENAI_API_KEY": "OpenAI embeddings / captioning",
    "ANTHROPIC_API_KEY": "Anthropic captioning",
    "GEMINI_API_KEY": "Gemini captioning",
    "TYPESAFE_API_KEY": "Jev reranker",
}


@dataclass(frozen=True)
class Settings:
    database_url: str
    data_dir: Path

    @property
    def blob_dir(self) -> Path:
        return self.data_dir / "blobs"

    def api_key(self, name: str) -> str | None:
        value = os.environ.get(name, "").strip()
        return value or None


def load_settings(env_file: Path | None = None) -> Settings:
    """Read settings; values already in the environment win over the `.env` file."""
    load_dotenv(env_file or Path.cwd() / ".env", override=False)
    return Settings(
        database_url=os.environ.get("MMRAG_DATABASE_URL", DEFAULT_DATABASE_URL),
        data_dir=Path(os.environ.get("MMRAG_DATA_DIR", "./data")).expanduser().resolve(),
    )
