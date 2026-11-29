from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "sim", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        parsed = int(raw_value)
    except ValueError:
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True)
class AppConfig:
    """Centralized application configuration."""

    db_path: Path
    legacy_notes_path: Path
    embedding_model_name: str
    intent_threshold: float
    ambiguity_margin: float
    tts_enabled: bool
    cache_dir: Path
    open_browser: bool = True
    stt_language: str = "pt-BR"
    stt_sample_rate: int = 16_000
    default_city: str | None = None
    http_timeout: float = 10.0
    tts_engine: str = "edge"
    edge_voice: str = "pt-BR-ThalitaMultilingualNeural"
    edge_rate: str = "+0%"
    kokoro_dir: Path | None = None
    kokoro_voice: str = "pf_dora"
    kokoro_speed: float = 1.0

    @classmethod
    def from_env(
        cls,
        *,
        db_path: Path | None = None,
        tts_enabled: bool | None = None,
    ) -> AppConfig:
        base_cache = Path(
            os.getenv("PLN_CACHE_DIR")
            or Path(tempfile.gettempdir()) / "pln_proj_cache"
        )
        resolved_db = db_path or Path(
            os.getenv("PLN_DB_PATH") or "data/pln_proj.db"
        )
        resolved_legacy = Path(
            os.getenv("PLN_LEGACY_NOTES_PATH") or "lembretes.txt"
        )
        resolved_tts = (
            tts_enabled
            if tts_enabled is not None
            else _env_bool("PLN_TTS_ENABLED", True)
        )
        raw_city = (os.getenv("PLN_DEFAULT_CITY") or "").strip()
        raw_timeout = _env_float("PLN_HTTP_TIMEOUT", 10.0)
        raw_kokoro_dir = (os.getenv("PLN_KOKORO_DIR") or "").strip()
        raw_kokoro_speed = _env_float("PLN_KOKORO_SPEED", 1.0)
        raw_edge_voice = (
            os.getenv("PLN_TTS_VOICE")
            or os.getenv("PLN_EDGE_VOICE")
            or "pt-BR-ThalitaMultilingualNeural"
        ).strip()
        raw_edge_rate = (os.getenv("PLN_TTS_RATE") or "+0%").strip()
        return cls(
            db_path=resolved_db,
            legacy_notes_path=resolved_legacy,
            embedding_model_name=(
                os.getenv("PLN_EMBEDDING_MODEL")
                or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            ),
            intent_threshold=_env_float("PLN_INTENT_THRESHOLD", 0.58),
            ambiguity_margin=_env_float("PLN_AMBIGUITY_MARGIN", 0.03),
            tts_enabled=resolved_tts,
            cache_dir=base_cache,
            open_browser=_env_bool("PLN_OPEN_BROWSER", True),
            stt_language=os.getenv("PLN_STT_LANGUAGE") or "pt-BR",
            stt_sample_rate=_env_int("PLN_STT_SAMPLE_RATE", 16_000),
            default_city=raw_city or None,
            http_timeout=raw_timeout if raw_timeout > 0 else 10.0,
            tts_engine=(os.getenv("PLN_TTS_ENGINE") or "edge").strip().lower(),
            edge_voice=raw_edge_voice or "pt-BR-ThalitaMultilingualNeural",
            edge_rate=raw_edge_rate or "+0%",
            kokoro_dir=Path(raw_kokoro_dir) if raw_kokoro_dir else None,
            kokoro_voice=(os.getenv("PLN_KOKORO_VOICE") or "pf_dora").strip() or "pf_dora",
            kokoro_speed=raw_kokoro_speed if raw_kokoro_speed > 0 else 1.0,
        )
