from __future__ import annotations

import asyncio
import atexit
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable
import urllib.request
import wave
import weakref
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from pln_proj.utils import MONTHS_PT, USER_AGENT

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

try:
    import edge_tts
except Exception:
    edge_tts = None

try:
    import aiohttp
    from edge_tts.communicate import (
        _SSL_CTX as _EDGE_SSL_CTX,
        connect_id as _edge_connect_id,
        date_to_string as _edge_date_to_string,
        get_headers_and_data as _edge_get_headers_and_data,
        mkssml as _edge_mkssml,
        remove_incompatible_characters as _edge_remove_incompatible_chars,
        split_text_by_byte_length as _edge_split_text_by_byte_length,
        ssml_headers_plus_data as _edge_ssml_headers_plus_data,
    )
    from edge_tts.constants import (
        SEC_MS_GEC_VERSION as _EDGE_SEC_MS_GEC_VERSION,
        WSS_HEADERS as _EDGE_WSS_HEADERS,
        WSS_URL as _EDGE_WSS_URL,
    )
    from edge_tts.data_classes import TTSConfig as _EdgeTTSConfig
    from edge_tts.drm import DRM as _EdgeDRM

    _EDGE_PERSISTENT_AVAILABLE = True
except Exception:
    aiohttp = None
    _EDGE_PERSISTENT_AVAILABLE = False

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    import pygame
except ImportError:
    pygame = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    from kokoro_onnx import Kokoro as _KokoroClass
except Exception:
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

DEFAULT_PERSISTENT_CACHE_DIR = Path.home() / ".cache" / "bebeta-assistente"
DEFAULT_TTS_CACHE_DIR = DEFAULT_PERSISTENT_CACHE_DIR / "tts"
DEFAULT_KOKORO_DIR = DEFAULT_PERSISTENT_CACHE_DIR / "kokoro"
DEFAULT_CHUNK_MAX_CHARS = 140

_DATE_FULL_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DATE_SHORT_RE = re.compile(r"(?<!/)\b(\d{1,2})/(\d{1,2})\b(?!/\d)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")


def _unlink_quietly(file_path: Path) -> None:
    try:
        file_path.unlink(missing_ok=True)
    except OSError:
        pass


def normalize_text_for_speech(text: str) -> str:
    cleaned_text = text.strip()
    if not cleaned_text:
        return ""

    def _replace_full_date(match: re.Match[str]) -> str:
        day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{day} de {MONTHS_PT[month - 1]} de {year}"
        return match.group(0)

    def _replace_short_date(match: re.Match[str]) -> str:
        day, month = int(match.group(1)), int(match.group(2))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{day} de {MONTHS_PT[month - 1]}"
        return match.group(0)

    cleaned_text = _DATE_FULL_RE.sub(_replace_full_date, cleaned_text)
    cleaned_text = _DATE_SHORT_RE.sub(_replace_short_date, cleaned_text)
    cleaned_text = re.sub(r"\s*°\s*C\b", " graus Celsius", cleaned_text)
    cleaned_text = re.sub(r"\bkm/h\b", "quilômetros por hora", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = re.sub(r"(\d)\s*mm\b", r"\1 milímetros", cleaned_text, flags=re.IGNORECASE)
    cleaned_text = cleaned_text.replace("[✓]", "concluída,")
    cleaned_text = cleaned_text.replace("[ ]", "")
    cleaned_text = cleaned_text.replace("anotação(ões)", "anotações")
    cleaned_text = cleaned_text.replace("dia(s)", "dias")
    cleaned_text = cleaned_text.replace("removida(s)", "removidas")
    cleaned_text = re.sub(r"#(\d+)\b", r"número \1", cleaned_text)
    cleaned_text = cleaned_text.replace("·", ",")
    cleaned_text = cleaned_text.replace("—", ",")
    cleaned_text = re.sub(r"^\s*-\s+", "", cleaned_text, flags=re.MULTILINE)
    cleaned_text = re.sub(r"\s*\n+\s*", ". ", cleaned_text)
    cleaned_text = re.sub(r"\.{2,}", ".", cleaned_text)
    cleaned_text = re.sub(r"\s{2,}", " ", cleaned_text)
    return cleaned_text.strip()


def split_speech_chunks(text: str, *, max_chars: int = DEFAULT_CHUNK_MAX_CHARS) -> list[str]:
    cleaned_text = text.strip()
    if not cleaned_text:
        return []
    if len(cleaned_text) <= max_chars:
        return [cleaned_text]

    raw_units: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(cleaned_text):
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
    current_chunk = ""
    for unit in raw_units:
        if not current_chunk:
            current_chunk = unit
        elif len(current_chunk) + 1 + len(unit) <= max_chars:
            current_chunk = f"{current_chunk} {unit}"
        else:
            chunks.append(current_chunk)
            current_chunk = unit
    if current_chunk:
        chunks.append(current_chunk)
    return chunks or [cleaned_text]


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    audio_samples = np.asarray(samples)
    if audio_samples.ndim > 1:
        audio_samples = audio_samples.reshape(-1)
    if np.issubdtype(audio_samples.dtype, np.floating):
        pcm16 = (np.clip(audio_samples, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        pcm16 = audio_samples.astype("<i2")

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".wav.part")
    try:
        with wave.open(str(temp_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(int(sample_rate))
            wav_file.writeframes(pcm16.tobytes())
        temp_path.replace(path)
    except Exception:
        _unlink_quietly(temp_path)
        raise


def _download_file_atomic(url: str, destination: Path, *, timeout: float = 120.0) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f"{destination.name}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with temp_path.open("wb") as output_file:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    output_file.write(chunk)
        temp_path.replace(destination)
    except Exception:
        _unlink_quietly(temp_path)
        raise


def _select_portuguese_voice(tts_engine: Any) -> None:
    voices = tts_engine.getProperty("voices") or []
    priorities = ("pt-br", "pt_br", "brazil", "portuguese", "pt")
    for priority_term in priorities:
        for voice in voices:
            languages = " ".join(
                language.decode("utf-8", errors="ignore")
                if isinstance(language, bytes)
                else str(language)
                for language in (getattr(voice, "languages", None) or [])
            )
            description = (
                f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')} {languages}".lower()
            )
            if priority_term in description:
                tts_engine.setProperty("voice", voice.id)
                return


class _EdgePersistentClient:
    """Keeps a reusable WebSocket connection to Microsoft Edge TTS on a background loop."""

    def __init__(
        self,
        *,
        connect_timeout: float = 10.0,
        receive_timeout: float = 30.0,
        heartbeat: float = 20.0,
    ) -> None:
        self._connect_timeout = connect_timeout
        self._receive_timeout = receive_timeout
        self._heartbeat = heartbeat
        self._state_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any | None = None
        self._ws: Any | None = None
        self._ws_lock: asyncio.Lock | None = None
        self._closed = False

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Edge TTS persistent client is closed.")
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop

            loop = asyncio.new_event_loop()
            ready_event = threading.Event()

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                ready_event.set()
                loop.run_forever()

            thread = threading.Thread(target=_run_loop, daemon=True, name="pln-edge-ws")
            thread.start()
            ready_event.wait(timeout=5.0)
            self._loop = loop
            self._thread = thread
            self._ws_lock = None
            return loop

    def _get_ws_lock(self) -> asyncio.Lock:
        if self._ws_lock is None:
            self._ws_lock = asyncio.Lock()
        return self._ws_lock

    @staticmethod
    def _build_ws_url() -> str:
        return (
            f"{_EDGE_WSS_URL}&ConnectionId={_edge_connect_id()}"
            f"&Sec-MS-GEC={_EdgeDRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={_EDGE_SEC_MS_GEC_VERSION}"
        )

    async def _close_ws(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def _open_ws(self) -> Any:
        assert aiohttp is not None
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(
                total=None,
                connect=None,
                sock_connect=self._connect_timeout,
                sock_read=self._receive_timeout,
            )
            self._session = aiohttp.ClientSession(trust_env=True, timeout=timeout)

        try:
            ws = await self._session.ws_connect(
                self._build_ws_url(),
                compress=15,
                headers=_EdgeDRM.headers_with_muid(_EDGE_WSS_HEADERS),
                ssl=_EDGE_SSL_CTX,
                heartbeat=self._heartbeat,
            )
        except aiohttp.ClientResponseError as error:
            if error.status != 403:
                raise
            _EdgeDRM.handle_client_response_error(error)
            ws = await self._session.ws_connect(
                self._build_ws_url(),
                compress=15,
                headers=_EdgeDRM.headers_with_muid(_EDGE_WSS_HEADERS),
                ssl=_EDGE_SSL_CTX,
                heartbeat=self._heartbeat,
            )

        await ws.send_str(
            f"X-Timestamp:{_edge_date_to_string()}\r\n"
            "Content-Type:application/json; charset=utf-8\r\n"
            "Path:speech.config\r\n\r\n"
            '{"context":{"synthesis":{"audio":{"metadataoptions":{'
            '"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"false"'
            "},"
            '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"'
            "}}}}\r\n"
        )
        self._ws = ws
        return ws

    async def _ensure_ws(self) -> Any:
        if self._ws is not None and not self._ws.closed:
            return self._ws
        await self._close_ws()
        return await self._open_ws()

    async def _warm_up_async(self) -> None:
        if self._closed:
            return
        async with self._get_ws_lock():
            if not self._closed:
                await self._ensure_ws()

    def warm_up(self) -> None:
        if not _EDGE_PERSISTENT_AVAILABLE or self._closed:
            return
        try:
            loop = self._ensure_loop()
            future = asyncio.run_coroutine_threadsafe(self._warm_up_async(), loop)

            def _swallow_error(done_future: Any) -> None:
                try:
                    done_future.result()
                except Exception:
                    pass

            future.add_done_callback(_swallow_error)
        except Exception:
            pass

    async def _synthesize_segment(self, ws: Any, tts_config: Any, escaped_segment: bytes) -> bytes:
        assert aiohttp is not None
        await ws.send_str(
            _edge_ssml_headers_plus_data(
                _edge_connect_id(),
                _edge_date_to_string(),
                _edge_mkssml(tts_config, escaped_segment),
            )
        )
        audio_chunks: list[bytes] = []
        while True:
            msg = await ws.receive(timeout=self._receive_timeout)
            if msg.type == aiohttp.WSMsgType.TEXT:
                encoded_data = msg.data.encode("utf-8")
                header_end = encoded_data.find(b"\r\n\r\n")
                if header_end >= 0:
                    headers, _ = _edge_get_headers_and_data(encoded_data, header_end)
                    if headers.get(b"Path") == b"turn.end":
                        break
            elif msg.type == aiohttp.WSMsgType.BINARY:
                if len(msg.data) < 2:
                    continue
                header_length = int.from_bytes(msg.data[:2], "big")
                if header_length > len(msg.data):
                    continue
                headers, data = _edge_get_headers_and_data(msg.data, header_length)
                if (
                    headers.get(b"Path") == b"audio"
                    and headers.get(b"Content-Type") == b"audio/mpeg"
                    and data
                ):
                    audio_chunks.append(data)
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                raise ConnectionError("Edge TTS WebSocket closed before turn.end")

        if not audio_chunks:
            raise RuntimeError("No audio received from Edge TTS")
        return b"".join(audio_chunks)

    async def _synthesize_async(
        self,
        text: str,
        *,
        voice: str,
        rate: str,
        pitch: str,
    ) -> bytes:
        tts_config = _EdgeTTSConfig(voice, rate, "+0%", pitch, "SentenceBoundary")
        segments = list(
            _edge_split_text_by_byte_length(
                xml_escape(_edge_remove_incompatible_chars(text)),
                4096,
            )
        )
        if not segments:
            return b""

        async with self._get_ws_lock():
            for attempt in range(2):
                if self._closed:
                    raise RuntimeError("Edge TTS persistent client is closed.")
                try:
                    ws = await self._ensure_ws()
                    parts = [
                        await self._synthesize_segment(ws, tts_config, segment)
                        for segment in segments
                    ]
                    return b"".join(parts)
                except Exception:
                    await self._close_ws()
                    if attempt == 1:
                        raise
        return b""

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        rate: str,
        pitch: str,
    ) -> bytes:
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(
            self._synthesize_async(text, voice=voice, rate=rate, pitch=pitch),
            loop,
        )
        return future.result(timeout=self._connect_timeout + self._receive_timeout + 5.0)

    async def _close_async(self) -> None:
        await self._close_ws()
        session = self._session
        self._session = None
        if session is not None and not session.closed:
            try:
                await session.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None

        if loop is None:
            return
        try:
            if loop.is_running():
                close_future = asyncio.run_coroutine_threadsafe(self._close_async(), loop)
                try:
                    close_future.result(timeout=2.0)
                except Exception:
                    pass
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
            if not loop.is_running() and not loop.is_closed():
                loop.close()
        except Exception:
            pass


def _close_service_weakref(service_ref: weakref.ReferenceType[SpeechService]) -> None:
    service = service_ref()
    if service is not None:
        service.close()


class SpeechService:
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
        download_handler: Callable[[str, Path], None] | None = None,
        chunk_max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    ) -> None:
        self.enabled = enabled
        self.muted = not enabled
        self.cache_dir = cache_dir or DEFAULT_TTS_CACHE_DIR
        self.engine = (engine or "edge").strip().lower()
        self.edge_voice = edge_voice or EDGE_DEFAULT_VOICE
        self.edge_rate = edge_rate or EDGE_DEFAULT_RATE
        self.edge_pitch = edge_pitch or EDGE_DEFAULT_PITCH
        self._edge_communicate_factory = edge_communicate_factory

        self.kokoro_dir = kokoro_dir or DEFAULT_KOKORO_DIR
        self.kokoro_model_path = kokoro_model_path or (self.kokoro_dir / KOKORO_MODEL_FILENAME)
        self.kokoro_voices_path = kokoro_voices_path or (self.kokoro_dir / KOKORO_VOICES_FILENAME)
        self.kokoro_voice = kokoro_voice or KOKORO_DEFAULT_VOICE
        self.kokoro_lang = kokoro_lang or KOKORO_DEFAULT_LANG
        self.kokoro_speed = max(0.5, min(2.0, float(kokoro_speed)))
        self.kokoro_auto_download = kokoro_auto_download
        self._kokoro_factory = kokoro_factory
        self._download_handler = download_handler or _download_file_atomic
        self.chunk_max_chars = max(60, int(chunk_max_chars))

        self._lock = threading.Lock()
        self._mixer_lock = threading.Lock()
        self._kokoro_lock = threading.Lock()
        self._edge_client_lock = threading.Lock()
        self._live_synth_lock = threading.Lock()
        self._live_synth_active = 0
        self._prewarm_can_run = threading.Event()
        self._prewarm_can_run.set()
        self._stop_event = threading.Event()
        self._generation = 0
        self._closed = False
        self._mixer_ready: bool | None = None
        self._edge_client: _EdgePersistentClient | None = None
        self._prewarm_thread: threading.Thread | None = None
        self._kokoro_instance: Any | None = None
        self._kokoro_failed = False
        self._pyttsx3_engine: Any | None = None

        atexit.register(_close_service_weakref, weakref.ref(self))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._prewarm_can_run.set()
        self.stop()
        with self._edge_client_lock:
            edge_client = self._edge_client
            self._edge_client = None
        if edge_client is not None:
            edge_client.close()

    def _ensure_edge_client(self) -> _EdgePersistentClient:
        with self._edge_client_lock:
            if self._edge_client is None:
                self._edge_client = _EdgePersistentClient()
            return self._edge_client

    @contextmanager
    def _live_synthesis_scope(self) -> Iterator[None]:
        with self._live_synth_lock:
            self._live_synth_active += 1
            self._prewarm_can_run.clear()
        try:
            yield
        finally:
            with self._live_synth_lock:
                self._live_synth_active = max(0, self._live_synth_active - 1)
                if self._live_synth_active == 0:
                    self._prewarm_can_run.set()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.stop()
        return self.muted

    def stop(self) -> None:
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
        return self._closed or self._stop_event.is_set() or generation != self._generation

    def _ensure_mixer(self) -> bool:
        if pygame is None:
            self._mixer_ready = False
            return False
        if self._mixer_ready is not None:
            return self._mixer_ready
        with self._mixer_lock:
            if self._mixer_ready is not None:
                return self._mixer_ready
            try:
                if not pygame.mixer.get_init():
                    pygame.mixer.init()
                self._mixer_ready = True
            except Exception:
                self._mixer_ready = False
            return self._mixer_ready

    def warm_up(self, *, connect_edge: bool = True) -> None:
        if not self.enabled or self.muted or self._closed:
            return
        self._ensure_mixer()
        if (
            self.engine == "edge"
            and connect_edge
            and self._edge_communicate_factory is None
            and _EDGE_PERSISTENT_AVAILABLE
        ):
            self._ensure_edge_client().warm_up()

    def _is_chunk_cached(self, chunk: str) -> bool:
        if self.engine == "edge":
            cache_prefix = f"edge:{self.edge_voice}:{self.edge_rate}:{self.edge_pitch}:"
            extension = ".mp3"
        elif self.engine == "kokoro":
            cache_prefix = (
                f"kokoro:{self.kokoro_voice}:{self.kokoro_lang}:{self.kokoro_speed:.2f}:"
            )
            extension = ".wav"
        elif self.engine == "gtts":
            cache_prefix = ""
            extension = ".mp3"
        else:
            return True

        cache_key = f"{cache_prefix}{chunk}"
        text_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / f"{text_hash}{extension}"
        return cache_path.exists() and cache_path.stat().st_size > 0

    def _prewarm_single_chunk(self, chunk: str) -> Path | None:
        if self.engine == "edge":
            return self.prepare_edge_mp3(chunk, normalized=True)
        if self.engine == "kokoro":
            return self.prepare_kokoro_wav(chunk, normalized=True, allow_download=False)
        if self.engine == "gtts":
            return self.prepare_gtts_mp3(chunk, normalized=True)
        return None

    def prewarm_phrases(self, phrases: Iterable[str]) -> None:
        if not self.enabled or self.muted or self._closed or self.engine == "offline":
            return

        pending_chunks: list[str] = []
        seen_chunks: set[str] = set()
        for phrase in phrases:
            spoken_text = normalize_text_for_speech(phrase)
            if not spoken_text:
                continue
            for chunk in split_speech_chunks(spoken_text, max_chars=self.chunk_max_chars):
                if chunk in seen_chunks:
                    continue
                seen_chunks.add(chunk)
                if not self._is_chunk_cached(chunk):
                    pending_chunks.append(chunk)

        if not pending_chunks:
            return

        def _worker() -> None:
            for chunk in pending_chunks:
                if self._closed or self.muted or not self.enabled:
                    return
                self._prewarm_can_run.wait()
                if self._closed or self.muted or not self.enabled:
                    return
                if self._is_chunk_cached(chunk):
                    continue
                result = self._prewarm_single_chunk(chunk)
                if result is None:
                    return
                time.sleep(0.05)

        prewarm_thread = threading.Thread(
            target=_worker,
            daemon=True,
            name="pln-tts-prewarm",
        )
        self._prewarm_thread = prewarm_thread
        prewarm_thread.start()

    def ensure_kokoro_assets(
        self,
        *,
        allow_download: bool | None = None,
    ) -> tuple[Path, Path] | None:
        can_download = self.kokoro_auto_download if allow_download is None else allow_download
        for asset_path, asset_url in (
            (self.kokoro_model_path, KOKORO_MODEL_URL),
            (self.kokoro_voices_path, KOKORO_VOICES_URL),
        ):
            if asset_path.exists():
                continue
            if not can_download:
                return None
            try:
                self._download_handler(asset_url, asset_path)
            except Exception:
                return None
        return self.kokoro_model_path, self.kokoro_voices_path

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
        if not self.enabled or self.muted:
            return False
        self._ensure_mixer()
        if self.engine == "kokoro":
            return self._ensure_kokoro() is not None
        if self.engine == "edge":
            return (self._edge_communicate_factory or edge_tts) is not None
        return True

    def _cached_audio_path(
        self,
        text: str,
        *,
        normalized: bool,
        cache_prefix: str,
        extension: str,
    ) -> tuple[str, Path] | None:
        spoken_text = text.strip() if normalized else normalize_text_for_speech(text)
        if not spoken_text:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"{cache_prefix}{spoken_text}"
        text_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return spoken_text, self.cache_dir / f"{text_hash}{extension}"

    def prepare_edge_mp3(self, text: str, *, normalized: bool = False) -> Path | None:
        communicate_factory = self._edge_communicate_factory
        use_persistent = communicate_factory is None and _EDGE_PERSISTENT_AVAILABLE
        if not use_persistent and communicate_factory is None:
            if edge_tts is None:
                return None
            communicate_factory = edge_tts.Communicate

        temp_path: Path | None = None
        try:
            cached = self._cached_audio_path(
                text,
                normalized=normalized,
                cache_prefix=f"edge:{self.edge_voice}:{self.edge_rate}:{self.edge_pitch}:",
                extension=".mp3",
            )
            if cached is None:
                return None
            spoken_text, cache_path = cached
            if cache_path.exists() and cache_path.stat().st_size > 0:
                return cache_path

            temp_path = cache_path.with_name(f"{cache_path.name}.{threading.get_ident()}.part")
            if use_persistent:
                audio_bytes = self._ensure_edge_client().synthesize(
                    spoken_text,
                    voice=self.edge_voice,
                    rate=self.edge_rate,
                    pitch=self.edge_pitch,
                )
                if not audio_bytes:
                    return None
                temp_path.write_bytes(audio_bytes)
            else:
                assert communicate_factory is not None
                communicate = communicate_factory(
                    spoken_text,
                    voice=self.edge_voice,
                    rate=self.edge_rate,
                    pitch=self.edge_pitch,
                )
                communicate.save_sync(str(temp_path))

            if not temp_path.exists() or temp_path.stat().st_size == 0:
                _unlink_quietly(temp_path)
                return None
            temp_path.replace(cache_path)
            return cache_path
        except Exception:
            if temp_path is not None:
                _unlink_quietly(temp_path)
            return None

    def prepare_kokoro_wav(
        self,
        text: str,
        *,
        normalized: bool = False,
        allow_download: bool | None = None,
    ) -> Path | None:
        try:
            cached = self._cached_audio_path(
                text,
                normalized=normalized,
                cache_prefix=f"kokoro:{self.kokoro_voice}:{self.kokoro_lang}:{self.kokoro_speed:.2f}:",
                extension=".wav",
            )
            if cached is None:
                return None
            spoken_text, cache_path = cached
            if cache_path.exists():
                return cache_path

            kokoro_engine = self._ensure_kokoro(allow_download=allow_download)
            if kokoro_engine is None:
                return None

            with self._kokoro_lock:
                samples, sample_rate = kokoro_engine.create(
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
        if gTTS is None:
            return None
        temp_path: Path | None = None
        try:
            cached = self._cached_audio_path(
                text,
                normalized=normalized,
                cache_prefix="",
                extension=".mp3",
            )
            if cached is None:
                return None
            spoken_text, cache_path = cached
            if cache_path.exists() and cache_path.stat().st_size > 0:
                return cache_path

            temp_path = cache_path.with_name(f"{cache_path.name}.{threading.get_ident()}.tmp")
            gTTS(text=spoken_text, lang="pt", tld="com.br").save(str(temp_path))
            if not temp_path.exists() or temp_path.stat().st_size == 0:
                _unlink_quietly(temp_path)
                return None
            temp_path.replace(cache_path)
            return cache_path
        except Exception:
            if temp_path is not None:
                _unlink_quietly(temp_path)
            return None

    def _synthesize_chunk(self, chunk: str) -> Path | None:
        if self.engine == "edge":
            audio_path = self.prepare_edge_mp3(chunk, normalized=True)
            if audio_path is not None:
                return audio_path
            audio_path = self.prepare_kokoro_wav(chunk, normalized=True, allow_download=False)
            if audio_path is not None:
                return audio_path
            return self.prepare_gtts_mp3(chunk, normalized=True)

        if self.engine == "kokoro":
            audio_path = self.prepare_kokoro_wav(chunk, normalized=True)
            if audio_path is not None:
                return audio_path
            audio_path = self.prepare_edge_mp3(chunk, normalized=True)
            if audio_path is not None:
                return audio_path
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
                offline_engine = pyttsx3.init()
                offline_engine.setProperty("rate", 180)
                _select_portuguese_voice(offline_engine)
                self._pyttsx3_engine = offline_engine
            self._pyttsx3_engine.say(spoken_text)
            self._pyttsx3_engine.runAndWait()
        except Exception:
            self._pyttsx3_engine = None

    def _synthesize_live_chunk(self, chunk: str) -> Path | None:
        with self._live_synthesis_scope():
            return self._synthesize_chunk(chunk)

    def _iter_synthesized_chunks(
        self,
        chunks: list[str],
        generation: int,
    ) -> Iterator[Path | None]:
        if len(chunks) == 1:
            yield self._synthesize_live_chunk(chunks[0])
            return

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pln-tts-synth")
        try:
            current_audio = self._synthesize_live_chunk(chunks[0])
            for chunk_index in range(len(chunks)):
                if self._is_cancelled(generation):
                    return
                next_future = (
                    executor.submit(self._synthesize_live_chunk, chunks[chunk_index + 1])
                    if chunk_index + 1 < len(chunks)
                    else None
                )
                yield current_audio
                if next_future is None or self._is_cancelled(generation):
                    return
                current_audio = next_future.result()
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _speak_for_generation(self, text: str, generation: int) -> None:
        if self.muted or not self.enabled or not text.strip():
            return

        spoken_text = normalize_text_for_speech(text)
        if not spoken_text:
            return

        if self.engine == "offline":
            if not self._is_cancelled(generation):
                self._speak_offline(spoken_text)
            return

        chunks = split_speech_chunks(spoken_text, max_chars=self.chunk_max_chars)
        played_any = False
        for audio_path in self._iter_synthesized_chunks(chunks, generation):
            if self._is_cancelled(generation):
                return
            if audio_path is not None and self._play_audio_file(audio_path, generation=generation):
                played_any = True
                continue
            if not played_any and not self._is_cancelled(generation):
                self._speak_offline(spoken_text)
            return

    def speak_sync(self, text: str) -> None:
        if self.muted or not self.enabled or not text.strip():
            return
        with self._lock:
            self._stop_event.clear()
            generation = self._generation
        self._speak_for_generation(text, generation)

    def speak(self, text: str, *, blocking: bool = False) -> None:
        if self.muted or not self.enabled or not text.strip():
            return
        self.stop()
        with self._lock:
            self._stop_event.clear()
            generation = self._generation
        if blocking:
            self._speak_for_generation(text, generation)
            return
        playback_thread = threading.Thread(
            target=self._speak_for_generation,
            args=(text, generation),
            daemon=True,
            name="pln-tts",
        )
        playback_thread.start()
