from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.request
import wave

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import edge_tts
except Exception:  # pragma: no cover
    edge_tts = None

try:
    from gtts import gTTS
except ImportError:  # pragma: no cover
    gTTS = None

try:
    import pygame
except ImportError:  # pragma: no cover
    pygame = None

try:
    import pyttsx3
except ImportError:  # pragma: no cover
    pyttsx3 = None

try:
    from kokoro_onnx import Kokoro as _KokoroClass
except Exception:  # pragma: no cover
    _KokoroClass = None


EDGE_DEFAULT_VOICE = "pt-BR-ThalitaMultilingualNeural"
EDGE_DEFAULT_RATE = "+0%"
EDGE_DEFAULT_PITCH = "+0Hz"

KOKORO_DEFAULT_VOICE = "pf_dora"
KOKORO_DEFAULT_LANG = "pt-br"
KOKORO_DEFAULT_SPEED = 1.0
KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

DEFAULT_CHUNK_MAX_CHARS = 140

_MONTHS_PT = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)

_DATE_FULL_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DATE_SHORT_RE = re.compile(r"(?<!/)\b(\d{1,2})/(\d{1,2})\b(?!/\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


def default_kokoro_dir() -> Path:
    """Return the default persistent directory for Kokoro ONNX model weights."""
    return Path.home() / ".cache" / "bebeta-assistente" / "kokoro"


def normalize_text_for_speech(text: str) -> str:
    """Clean UI symbols, dates, and units so Portuguese TTS sounds natural."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    def _replace_full_date(match: re.Match[str]) -> str:
        day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{day} de {_MONTHS_PT[month - 1]} de {year}"
        return match.group(0)

    def _replace_short_date(match: re.Match[str]) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{day} de {_MONTHS_PT[month - 1]}"
        return match.group(0)

    cleaned = _DATE_FULL_RE.sub(_replace_full_date, cleaned)
    cleaned = _DATE_SHORT_RE.sub(_replace_short_date, cleaned)
    cleaned = re.sub(r"\s*°\s*C\b", " graus Celsius", cleaned)
    cleaned = re.sub(r"\bkm/h\b", "quilômetros por hora", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(\d)\s*mm\b", r"\1 milímetros", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("[✓]", "concluída,")
    cleaned = cleaned.replace("[ ]", "")
    cleaned = cleaned.replace("anotação(ões)", "anotações")
    cleaned = cleaned.replace("dia(s)", "dias")
    cleaned = cleaned.replace("removida(s)", "removidas")
    cleaned = re.sub(r"#(\d+)\b", r"número \1", cleaned)
    cleaned = cleaned.replace("·", ",")
    cleaned = cleaned.replace("—", ",")
    cleaned = re.sub(r"^\s*-\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*\n+\s*", ". ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def split_speech_chunks(text: str, *, max_chars: int = DEFAULT_CHUNK_MAX_CHARS) -> list[str]:
    """Split long text on sentence/clause boundaries so playback can start with low latency."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    raw_units: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(cleaned):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            raw_units.append(sentence)
        else:
            for clause in _CLAUSE_SPLIT_RE.split(sentence):
                clause = clause.strip()
                if clause:
                    raw_units.append(clause)

    chunks: list[str] = []
    current = ""
    for unit in raw_units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks or [cleaned]


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 or int16 audio samples to a 16-bit PCM WAV file atomically."""
    arr = np.asarray(samples)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if np.issubdtype(arr.dtype, np.floating):
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        pcm16 = arr.astype("<i2")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".wav.part")
    try:
        with wave.open(str(tmp_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(sample_rate))
            wav_file.writeframes(pcm16.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise


def _download_file_atomic(url: str, destination: Path, *, timeout: float = 120.0) -> None:
    """Download a file to a temporary `.part` path and atomically replace destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f"{destination.name}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "bebeta-assistente/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with tmp_path.open("wb") as out:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
        os.replace(tmp_path, destination)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        raise


def _select_portuguese_voice(engine) -> None:
    """Select a Portuguese (preferably pt-BR) voice in pyttsx3."""
    voices = engine.getProperty("voices") or []
    priorities = ("pt-br", "pt_br", "brazil", "portuguese", "pt")
    for priority_term in priorities:
        for voice in voices:
            languages = " ".join(
                lang.decode("utf-8", errors="ignore") if isinstance(lang, bytes) else str(lang)
                for lang in (getattr(voice, "languages", None) or [])
            )
            description = (
                f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')} {languages}".lower()
            )
            if priority_term in description:
                engine.setProperty("voice", voice.id)
                return


class SpeechService:
    """Text-to-speech service with Edge Neural TTS primary and Kokoro/gTTS/offline fallback."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        cache_dir: Path | None = None,
        engine: str = "edge",
        edge_voice: str = EDGE_DEFAULT_VOICE,
        edge_rate: str = EDGE_DEFAULT_RATE,
        edge_pitch: str = EDGE_DEFAULT_PITCH,
        edge_communicate_factory: Callable[..., Any] | None = None,
        kokoro_dir: Path | None = None,
        kokoro_model_path: Path | None = None,
        kokoro_voices_path: Path | None = None,
        kokoro_voice: str = KOKORO_DEFAULT_VOICE,
        kokoro_lang: str = KOKORO_DEFAULT_LANG,
        kokoro_speed: float = KOKORO_DEFAULT_SPEED,
        kokoro_auto_download: bool = True,
        kokoro_factory: Callable[[str, str], Any] | None = None,
        download_fn: Callable[[str, Path], None] | None = None,
        chunk_max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    ) -> None:
        self.enabled = enabled
        self.muted = not enabled
        self.cache_dir = cache_dir or Path(tempfile.gettempdir()) / "pln_proj_tts_cache"
        self.engine = (engine or "edge").strip().lower()
        self.edge_voice = edge_voice or EDGE_DEFAULT_VOICE
        self.edge_rate = edge_rate or EDGE_DEFAULT_RATE
        self.edge_pitch = edge_pitch or EDGE_DEFAULT_PITCH
        self._edge_communicate_factory = edge_communicate_factory

        self.kokoro_dir = kokoro_dir or default_kokoro_dir()
        self.kokoro_model_path = kokoro_model_path or (self.kokoro_dir / KOKORO_MODEL_FILENAME)
        self.kokoro_voices_path = kokoro_voices_path or (self.kokoro_dir / KOKORO_VOICES_FILENAME)
        self.kokoro_voice = kokoro_voice or KOKORO_DEFAULT_VOICE
        self.kokoro_lang = kokoro_lang or KOKORO_DEFAULT_LANG
        self.kokoro_speed = max(0.5, min(2.0, float(kokoro_speed)))
        self.kokoro_auto_download = kokoro_auto_download
        self._kokoro_factory = kokoro_factory
        self._download_fn = download_fn or _download_file_atomic
        self.chunk_max_chars = max(60, int(chunk_max_chars))

        self._lock = threading.Lock()
        self._kokoro_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._generation = 0
        self._mixer_ready: bool | None = None
        self._kokoro_instance: Any | None = None
        self._kokoro_failed = False
        self._pyttsx3_engine = None
        self._play_thread: threading.Thread | None = None

    @property
    def mixer_available(self) -> bool:
        return bool(self._ensure_mixer())

    def toggle_mute(self) -> bool:
        """Toggle mute state and stop active playback when muting."""
        self.muted = not self.muted
        if self.muted:
            self.stop()
        return self.muted

    def stop(self) -> None:
        """Stop any ongoing speech playback immediately."""
        with self._lock:
            self._generation += 1
            self._stop_event.set()
        if self._mixer_ready and pygame is not None:
            try:
                if pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()
            except Exception:
                pass

    def _is_cancelled(self, generation: int) -> bool:
        return self._stop_event.is_set() or generation != self._generation

    def _ensure_mixer(self) -> bool:
        if pygame is None:
            self._mixer_ready = False
            return False
        if self._mixer_ready is not None:
            return self._mixer_ready
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._mixer_ready = True
        except Exception:
            self._mixer_ready = False
        return self._mixer_ready

    def ensure_kokoro_assets(self, *, allow_download: bool | None = None) -> tuple[Path, Path] | None:
        """Ensure Kokoro ONNX model and voices binary exist on disk, downloading if enabled."""
        model_path = self.kokoro_model_path
        voices_path = self.kokoro_voices_path
        can_download = self.kokoro_auto_download if allow_download is None else allow_download

        if not model_path.exists():
            if not can_download:
                return None
            try:
                self._download_fn(KOKORO_MODEL_URL, model_path)
            except Exception:
                return None

        if not voices_path.exists():
            if not can_download:
                return None
            try:
                self._download_fn(KOKORO_VOICES_URL, voices_path)
            except Exception:
                return None

        return model_path, voices_path

    def _ensure_kokoro(self, *, allow_download: bool | None = None) -> Any | None:
        if self._kokoro_instance is not None:
            return self._kokoro_instance
        if self._kokoro_failed:
            return None

        factory = self._kokoro_factory or _KokoroClass
        if factory is None:
            self._kokoro_failed = True
            return None

        with self._kokoro_lock:
            if self._kokoro_instance is not None:
                return self._kokoro_instance
            if self._kokoro_failed:
                return None
            assets = self.ensure_kokoro_assets(allow_download=allow_download)
            if assets is None:
                return None
            model_path, voices_path = assets
            try:
                self._kokoro_instance = factory(str(model_path), str(voices_path))
                return self._kokoro_instance
            except Exception:
                self._kokoro_failed = True
                return None

    def ensure_ready(self) -> bool:
        """Warm up the primary TTS engine."""
        if not self.enabled or self.muted:
            return False
        if self.engine == "kokoro":
            return self._ensure_kokoro() is not None
        if self.engine == "edge":
            return (self._edge_communicate_factory or edge_tts) is not None
        return True

    def prepare_edge_mp3(self, text: str, *, normalized: bool = False) -> Path | None:
        """Generate or retrieve a SHA-256 cached Edge Neural TTS MP3 file."""
        spoken_text = text.strip() if normalized else normalize_text_for_speech(text)
        if not spoken_text:
            return None

        comm_factory = self._edge_communicate_factory
        if comm_factory is None:
            if edge_tts is None:
                return None
            comm_factory = edge_tts.Communicate

        tmp_path: Path | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_key = (
                f"edge:{self.edge_voice}:{self.edge_rate}:{self.edge_pitch}:{spoken_text}"
            )
            text_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
            cache_path = self.cache_dir / f"{text_hash}.mp3"
            if cache_path.exists() and cache_path.stat().st_size > 0:
                return cache_path

            tmp_path = cache_path.with_name(f"{cache_path.name}.{threading.get_ident()}.part")
            communicate = comm_factory(
                spoken_text,
                voice=self.edge_voice,
                rate=self.edge_rate,
                pitch=self.edge_pitch,
            )
            communicate.save_sync(str(tmp_path))
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return None
            os.replace(tmp_path, cache_path)
            return cache_path
        except Exception:
            if tmp_path is not None:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except Exception:
                    pass
            return None

    def prepare_kokoro_wav(
        self,
        text: str,
        *,
        normalized: bool = False,
        allow_download: bool | None = None,
    ) -> Path | None:
        """Generate or retrieve a SHA-256 cached Kokoro WAV file."""
        spoken_text = text.strip() if normalized else normalize_text_for_speech(text)
        if not spoken_text:
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_key = (
                f"kokoro:{self.kokoro_voice}:{self.kokoro_lang}:"
                f"{self.kokoro_speed:.2f}:{spoken_text}"
            )
            text_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
            cache_path = self.cache_dir / f"{text_hash}.wav"
            if cache_path.exists():
                return cache_path

            kokoro = self._ensure_kokoro(allow_download=allow_download)
            if kokoro is None:
                return None

            with self._kokoro_lock:
                samples, sample_rate = kokoro.create(
                    spoken_text,
                    voice=self.kokoro_voice,
                    speed=self.kokoro_speed,
                    lang=self.kokoro_lang,
                )
            if samples is None or len(samples) == 0:
                return None
            _write_wav_pcm16(cache_path, samples, int(sample_rate))
            return cache_path
        except Exception:
            return None

    def prepare_gtts_mp3(self, text: str, *, normalized: bool = False) -> Path | None:
        """Generate or retrieve a SHA-256 cached gTTS MP3 file."""
        spoken_text = text.strip() if normalized else normalize_text_for_speech(text)
        if gTTS is None or not spoken_text:
            return None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            text_hash = hashlib.sha256(spoken_text.encode("utf-8")).hexdigest()
            cache_path = self.cache_dir / f"{text_hash}.mp3"
            if not cache_path.exists():
                gTTS(text=spoken_text, lang="pt", tld="com.br").save(str(cache_path))
            return cache_path
        except Exception:
            return None

    def _synthesize_chunk(self, chunk: str) -> Path | None:
        """Synthesize a normalized speech chunk using the active engine and fallback chain."""
        if self.engine == "edge":
            audio = self.prepare_edge_mp3(chunk, normalized=True)
            if audio is not None:
                return audio
            audio = self.prepare_kokoro_wav(chunk, normalized=True, allow_download=False)
            if audio is not None:
                return audio
            return self.prepare_gtts_mp3(chunk, normalized=True)

        if self.engine == "kokoro":
            audio = self.prepare_kokoro_wav(chunk, normalized=True)
            if audio is not None:
                return audio
            audio = self.prepare_edge_mp3(chunk, normalized=True)
            if audio is not None:
                return audio
            return self.prepare_gtts_mp3(chunk, normalized=True)

        if self.engine == "gtts":
            return self.prepare_gtts_mp3(chunk, normalized=True)

        return None

    def _play_with_pygame(self, audio_path: Path, *, generation: int) -> bool:
        if not self._ensure_mixer() or pygame is None:
            return False
        try:
            with self._lock:
                if self._is_cancelled(generation):
                    return True
                pygame.mixer.music.load(str(audio_path))
                pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                if self._is_cancelled(generation):
                    pygame.mixer.music.stop()
                    return True
                time.sleep(0.05)
            return True
        except Exception:
            return False

    def _play_with_ffplay(self, audio_path: Path, *, generation: int) -> bool:
        if self._is_cancelled(generation):
            return True
        ffplay_bin = shutil.which("ffplay")
        if not ffplay_bin:
            return False
        result = subprocess.run(
            [
                ffplay_bin,
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "quiet",
                "-af",
                "adelay=250|250",
                str(audio_path),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return result.returncode == 0

    def _play_audio_file(self, audio_path: Path, *, generation: int) -> bool:
        if self._is_cancelled(generation):
            return True
        if self._play_with_pygame(audio_path, generation=generation):
            return True
        return self._play_with_ffplay(audio_path, generation=generation)

    def _speak_offline(self, text: str) -> None:
        spoken_text = normalize_text_for_speech(text)
        if not spoken_text:
            return
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            try:
                subprocess.run(
                    [espeak_bin, "-v", "pt-br", "-s", "165", "--", spoken_text],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass

        if pyttsx3 is None:
            return
        try:
            if self._pyttsx3_engine is None:
                engine = pyttsx3.init()
                engine.setProperty("rate", 180)
                _select_portuguese_voice(engine)
                self._pyttsx3_engine = engine
            self._pyttsx3_engine.say(spoken_text)
            self._pyttsx3_engine.runAndWait()
        except Exception:
            self._pyttsx3_engine = None

    def _speak_for_generation(self, text: str, generation: int) -> None:
        if self.muted or not self.enabled or not text.strip():
            return

        spoken = normalize_text_for_speech(text)
        if not spoken:
            return

        if self.engine == "offline":
            if not self._is_cancelled(generation):
                self._speak_offline(spoken)
            return

        chunks = split_speech_chunks(spoken, max_chars=self.chunk_max_chars)
        if len(chunks) == 1:
            audio_path = self._synthesize_chunk(chunks[0])
            if audio_path is not None and self._play_audio_file(audio_path, generation=generation):
                return
            if not self._is_cancelled(generation):
                self._speak_offline(spoken)
            return

        # Pipeline chunk synthesis while the previous chunk is playing to minimize start delay.
        played_any = False
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pln-tts-synth") as pool:
            next_future = pool.submit(self._synthesize_chunk, chunks[0])
            for idx in range(len(chunks)):
                if self._is_cancelled(generation):
                    return
                current_future = next_future
                if idx + 1 < len(chunks):
                    next_future = pool.submit(self._synthesize_chunk, chunks[idx + 1])
                audio_path = current_future.result()
                if self._is_cancelled(generation):
                    return
                if audio_path is None:
                    if not played_any:
                        self._speak_offline(spoken)
                    return
                if self._play_audio_file(audio_path, generation=generation):
                    played_any = True
                else:
                    if not played_any and not self._is_cancelled(generation):
                        self._speak_offline(spoken)
                    return

    def speak_sync(self, text: str) -> None:
        """Synthesize and play speech synchronously."""
        if self.muted or not self.enabled or not text.strip():
            return
        with self._lock:
            self._stop_event.clear()
            generation = self._generation
        self._speak_for_generation(text, generation)

    def speak(self, text: str, *, blocking: bool = False) -> None:
        """Speak text (non-blocking by default to keep the terminal responsive)."""
        if self.muted or not self.enabled or not text.strip():
            return
        self.stop()
        with self._lock:
            self._stop_event.clear()
            generation = self._generation
        if blocking:
            self._speak_for_generation(text, generation)
            return
        thread = threading.Thread(
            target=self._speak_for_generation,
            args=(text, generation),
            daemon=True,
            name="pln-tts",
        )
        self._play_thread = thread
        thread.start()
