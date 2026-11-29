from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

from pln_proj.utils import DEFAULT_HTTP_TIMEOUT_SECONDS

DEFAULT_DATABASE_PATH = "data/pln_proj.db"
DEFAULT_LEGACY_NOTES_PATH = "lembretes.txt"
DEFAULT_CACHE_DIR_NAME = "pln_proj_cache"
DEFAULT_PERSISTENT_CACHE_DIR = Path.home() / ".cache" / "bebeta-assistente"
DEFAULT_TTS_CACHE_DIR = DEFAULT_PERSISTENT_CACHE_DIR / "tts"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_INTENT_THRESHOLD = 0.58
DEFAULT_AMBIGUITY_MARGIN = 0.03
DEFAULT_STT_LANGUAGE = "pt-BR"
DEFAULT_STT_SAMPLE_RATE = 16_000
DEFAULT_HTTP_TIMEOUT = DEFAULT_HTTP_TIMEOUT_SECONDS
DEFAULT_TTS_ENGINE = "edge"
DEFAULT_EDGE_VOICE = "pt-BR-ThalitaMultilingualNeural"
DEFAULT_EDGE_RATE = "+0%"
DEFAULT_KOKORO_VOICE = "pf_dora"
DEFAULT_KOKORO_SPEED = 1.0


def _env_bool(name: str, default: bool) -> bool:
    env_value = os.getenv(name)
    if env_value is None:
        return default
    return env_value.strip().lower() in {"1", "true", "sim", "yes", "on"}


def _env_float(name: str, default: float, *, positive_only: bool = False) -> float:
    env_value = os.getenv(name)
    if env_value is None:
        return default
    try:
        parsed_value = float(env_value)
    except ValueError:
        return default
    if positive_only and parsed_value <= 0:
        return default
    return parsed_value


def _env_int(name: str, default: int, *, positive_only: bool = False) -> int:
    env_value = os.getenv(name)
    if env_value is None:
        return default
    try:
        parsed_value = int(env_value)
    except ValueError:
        return default
    if positive_only and parsed_value <= 0:
        return default
    return parsed_value


@dataclass(frozen=True)
class AppConfig:
    database_path: Path
    legacy_notes_path: Path
    embedding_model_name: str
    intent_threshold: float
    ambiguity_margin: float
    tts_enabled: bool
    cache_dir: Path
    open_browser: bool = True
    stt_language: str = DEFAULT_STT_LANGUAGE
    stt_sample_rate: int = DEFAULT_STT_SAMPLE_RATE
    stt_device: int | str | None = None
    default_city: str | None = None
    http_timeout: float = DEFAULT_HTTP_TIMEOUT
    tts_engine: str = DEFAULT_TTS_ENGINE
    tts_cache_dir: Path | None = None
    edge_voice: str = DEFAULT_EDGE_VOICE
    edge_rate: str = DEFAULT_EDGE_RATE
    kokoro_dir: Path | None = None
    kokoro_voice: str = DEFAULT_KOKORO_VOICE
    kokoro_speed: float = DEFAULT_KOKORO_SPEED

    @classmethod
    def from_env(
        cls,
        *,
        database_path: Path | None = None,
        tts_enabled: bool | None = None,
    ) -> AppConfig:
        pln_cache_dir_env = (os.getenv("PLN_CACHE_DIR") or "").strip()
        cache_dir = Path(
            pln_cache_dir_env
            or Path(tempfile.gettempdir()) / DEFAULT_CACHE_DIR_NAME
        )
        tts_cache_dir_env = (os.getenv("PLN_TTS_CACHE_DIR") or "").strip()
        if tts_cache_dir_env:
            resolved_tts_cache_dir = Path(tts_cache_dir_env)
        elif pln_cache_dir_env:
            resolved_tts_cache_dir = cache_dir / "tts"
        else:
            resolved_tts_cache_dir = DEFAULT_TTS_CACHE_DIR
        resolved_database_path = database_path or Path(
            os.getenv("PLN_DB_PATH") or DEFAULT_DATABASE_PATH
        )
        resolved_legacy_notes_path = Path(
            os.getenv("PLN_LEGACY_NOTES_PATH") or DEFAULT_LEGACY_NOTES_PATH
        )
        resolved_tts_enabled = (
            tts_enabled
            if tts_enabled is not None
            else _env_bool("PLN_TTS_ENABLED", True)
        )
        default_city_text = (os.getenv("PLN_DEFAULT_CITY") or "").strip()
        stt_device_text = (os.getenv("PLN_STT_DEVICE") or "").strip()
        resolved_stt_device: int | str | None
        if not stt_device_text:
            resolved_stt_device = None
        else:
            try:
                resolved_stt_device = int(stt_device_text)
            except ValueError:
                resolved_stt_device = stt_device_text
        kokoro_dir_text = (os.getenv("PLN_KOKORO_DIR") or "").strip()
        edge_voice_text = (
            os.getenv("PLN_TTS_VOICE")
            or os.getenv("PLN_EDGE_VOICE")
            or DEFAULT_EDGE_VOICE
        ).strip()
        edge_rate_text = (os.getenv("PLN_TTS_RATE") or DEFAULT_EDGE_RATE).strip()
        kokoro_voice_text = (os.getenv("PLN_KOKORO_VOICE") or DEFAULT_KOKORO_VOICE).strip()
        return cls(
            database_path=resolved_database_path,
            legacy_notes_path=resolved_legacy_notes_path,
            embedding_model_name=(
                os.getenv("PLN_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
            ),
            intent_threshold=_env_float("PLN_INTENT_THRESHOLD", DEFAULT_INTENT_THRESHOLD),
            ambiguity_margin=_env_float("PLN_AMBIGUITY_MARGIN", DEFAULT_AMBIGUITY_MARGIN),
            tts_enabled=resolved_tts_enabled,
            cache_dir=cache_dir,
            open_browser=_env_bool("PLN_OPEN_BROWSER", True),
            stt_language=os.getenv("PLN_STT_LANGUAGE") or DEFAULT_STT_LANGUAGE,
            stt_sample_rate=_env_int(
                "PLN_STT_SAMPLE_RATE",
                DEFAULT_STT_SAMPLE_RATE,
                positive_only=True,
            ),
            stt_device=resolved_stt_device,
            default_city=default_city_text or None,
            http_timeout=_env_float(
                "PLN_HTTP_TIMEOUT",
                DEFAULT_HTTP_TIMEOUT,
                positive_only=True,
            ),
            tts_engine=(os.getenv("PLN_TTS_ENGINE") or DEFAULT_TTS_ENGINE).strip().lower(),
            tts_cache_dir=resolved_tts_cache_dir,
            edge_voice=edge_voice_text or DEFAULT_EDGE_VOICE,
            edge_rate=edge_rate_text or DEFAULT_EDGE_RATE,
            kokoro_dir=Path(kokoro_dir_text) if kokoro_dir_text else None,
            kokoro_voice=kokoro_voice_text or DEFAULT_KOKORO_VOICE,
            kokoro_speed=_env_float(
                "PLN_KOKORO_SPEED",
                DEFAULT_KOKORO_SPEED,
                positive_only=True,
            ),
        )
