from __future__ import annotations

from dataclasses import dataclass
import os
import queue
import select
import sys
import time
from typing import Any, Callable

import numpy as np

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None

try:
    import sounddevice
except (ImportError, OSError):
    sounddevice = None

try:
    import speech_recognition
except ImportError:
    speech_recognition = None


DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
DEFAULT_BLOCKSIZE = 1024
DEFAULT_LATENCY_SECONDS = 0.1
MIN_AUDIO_SECONDS = 0.2
MIC_COMMANDS = frozenset({"/mic", "/microfone"})
_UNINTELLIGIBLE_AUDIO_MESSAGE = (
    "Não consegui entender o que foi dito. Tente falar mais perto do microfone."
)


@dataclass(frozen=True)
class AudioCaptureResult:
    pcm_bytes: bytes
    sample_rate: int
    duration_seconds: float
    cancelled: bool = False
    error: str | None = None


@dataclass(frozen=True)
class TranscriptionResult:
    text: str | None = None
    error: str | None = None


def compute_rms_level(samples: np.ndarray, *, gain: float = 8.0) -> float:
    if samples.size == 0:
        return 0.0
    if np.issubdtype(samples.dtype, np.integer):
        float_samples = samples.astype(np.float32) / 32768.0
    else:
        float_samples = samples.astype(np.float32)
    rms_amplitude = float(np.sqrt(np.mean(np.square(float_samples))))
    return min(1.0, max(0.0, rms_amplitude * gain))


def format_volume_bars(level: float, width: int = 20) -> str:
    clamped_level = min(1.0, max(0.0, level))
    filled_width = round(clamped_level * width)
    return ("█" * filled_width) + ("░" * (width - filled_width))


class MicrophoneRecorder:
    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        blocksize: int = DEFAULT_BLOCKSIZE,
        latency: float | str = DEFAULT_LATENCY_SECONDS,
        device: int | str | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = max(0, int(blocksize))
        self.latency = latency
        self.device = device
        self._stream_factory = stream_factory
        self._active_sample_rate = sample_rate
        self._queue: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        self._chunks: list[bytes] = []
        self._level: float = 0.0
        self._overflow_count: int = 0
        self._started_at: float | None = None
        self._stream: Any | None = None

    @property
    def current_level(self) -> float:
        self._drain_queue()
        return self._level

    @property
    def overflow_count(self) -> int:
        return self._overflow_count

    @property
    def elapsed_seconds(self) -> float:
        if self._started_at is None:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    def _drain_queue(self, *, update_level: bool = True) -> None:
        last_chunk: bytes | None = None
        while True:
            try:
                chunk = self._queue.get_nowait()
            except queue.Empty:
                break
            if chunk:
                self._chunks.append(chunk)
                last_chunk = chunk

        if not update_level:
            return
        if last_chunk is not None:
            usable_bytes = len(last_chunk) - (len(last_chunk) % 2)
            if usable_bytes > 0:
                samples = np.frombuffer(last_chunk[:usable_bytes], dtype=np.int16)
                level = compute_rms_level(samples)
                self._level = max(level, self._level * 0.55)
        else:
            self._level *= 0.7

    def _reset_buffer(self) -> list[bytes]:
        self._drain_queue(update_level=False)
        captured_chunks = list(self._chunks)
        self._chunks.clear()
        self._level = 0.0
        return captured_chunks

    def _on_audio(
        self,
        indata: Any,
        _frames: int,
        _time_info: Any,
        status: Any,
    ) -> None:
        if status:
            self._overflow_count += 1
        if isinstance(indata, np.ndarray):
            pcm_chunk = (
                indata.tobytes()
                if indata.dtype == np.int16
                else np.asarray(indata, dtype=np.int16).tobytes()
            )
        else:
            pcm_chunk = bytes(indata)
        if pcm_chunk:
            self._queue.put(pcm_chunk)

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def _open_sounddevice_stream(self, sample_rate: int, blocksize: int) -> Any:
        assert sounddevice is not None
        stream_kwargs: dict[str, Any] = {
            "samplerate": sample_rate,
            "channels": self.channels,
            "dtype": "int16",
            "blocksize": blocksize,
            "latency": self.latency,
            "callback": self._on_audio,
        }
        if self.device is not None:
            stream_kwargs["device"] = self.device
        return sounddevice.RawInputStream(**stream_kwargs)

    def _query_default_input_samplerate(self) -> int | None:
        if sounddevice is None:
            return None
        try:
            device_info = sounddevice.query_devices(self.device, "input")
            default_rate = int(round(float(device_info["default_samplerate"])))
            return default_rate if default_rate > 0 else None
        except Exception:
            return None

    def start(self) -> str | None:
        self._reset_buffer()
        self._overflow_count = 0
        self._active_sample_rate = self.sample_rate
        self._started_at = time.monotonic()

        if self._stream_factory is not None:
            try:
                stream = self._stream_factory(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="int16",
                    callback=self._on_audio,
                )
                self._stream = stream
                stream.start()
                return None
            except Exception as error:
                self._close_stream()
                return f"Não foi possível acessar o microfone conectado: {error}"

        if sounddevice is None:
            return "Biblioteca 'sounddevice' indisponível para acesso ao microfone."

        try:
            stream = self._open_sounddevice_stream(self.sample_rate, self.blocksize)
        except Exception as primary_error:
            fallback_rate = self._query_default_input_samplerate()
            if fallback_rate is None or fallback_rate == self.sample_rate:
                self._close_stream()
                return f"Não foi possível acessar o microfone conectado: {primary_error}"
            try:
                fallback_blocksize = (
                    max(self.blocksize, round(fallback_rate * (self.blocksize / self.sample_rate)))
                    if self.blocksize > 0
                    else 0
                )
                stream = self._open_sounddevice_stream(fallback_rate, fallback_blocksize)
                self._active_sample_rate = fallback_rate
            except Exception as fallback_error:
                self._close_stream()
                return f"Não foi possível acessar o microfone conectado: {fallback_error}"

        try:
            self._stream = stream
            stream.start()
            return None
        except Exception as error:
            self._close_stream()
            return f"Não foi possível acessar o microfone conectado: {error}"

    def stop(self) -> AudioCaptureResult:
        self._close_stream()
        captured_chunks = self._reset_buffer()
        pcm_bytes = b"".join(captured_chunks)
        bytes_per_second = max(1, self._active_sample_rate * self.channels * 2)
        duration_seconds = len(pcm_bytes) / bytes_per_second
        return AudioCaptureResult(
            pcm_bytes=pcm_bytes,
            sample_rate=self._active_sample_rate,
            duration_seconds=duration_seconds,
        )

    def cancel(self) -> AudioCaptureResult:
        self._close_stream()
        self._reset_buffer()
        return AudioCaptureResult(
            pcm_bytes=b"",
            sample_rate=self._active_sample_rate,
            duration_seconds=0.0,
            cancelled=True,
        )


class SpeechToTextService:
    def __init__(
        self,
        *,
        language: str = "pt-BR",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        device: int | str | None = None,
        recognizer: Any | None = None,
        recorder_factory: Callable[[], MicrophoneRecorder] | None = None,
    ) -> None:
        self.language = language
        self.sample_rate = sample_rate
        self.device = device
        self._recognizer = recognizer
        self._recorder_factory = recorder_factory

    def create_recorder(self) -> MicrophoneRecorder:
        if self._recorder_factory is not None:
            return self._recorder_factory()
        return MicrophoneRecorder(
            sample_rate=self.sample_rate,
            device=self.device,
        )

    def transcribe(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int | None = None,
    ) -> TranscriptionResult:
        effective_sample_rate = sample_rate or self.sample_rate
        min_bytes = int(effective_sample_rate * 2 * MIN_AUDIO_SECONDS)
        if not pcm_bytes or len(pcm_bytes) < min_bytes:
            return TranscriptionResult(
                error="Áudio muito curto ou vazio. Fale um pouco mais antes de pressionar Enter."
            )

        if speech_recognition is None:
            return TranscriptionResult(
                error="Biblioteca 'SpeechRecognition' indisponível no ambiente."
            )

        recognizer = (
            self._recognizer
            if self._recognizer is not None
            else speech_recognition.Recognizer()
        )
        audio_data = speech_recognition.AudioData(pcm_bytes, effective_sample_rate, 2)
        try:
            raw_text = recognizer.recognize_google(audio_data, language=self.language)
        except speech_recognition.UnknownValueError:
            return TranscriptionResult(error=_UNINTELLIGIBLE_AUDIO_MESSAGE)
        except speech_recognition.RequestError as error:
            return TranscriptionResult(
                error=f"Falha ao acessar o serviço de reconhecimento de fala: {error}"
            )
        except Exception as error:
            return TranscriptionResult(
                error=f"Erro inesperado ao transcrever o áudio: {error}"
            )

        cleaned_text = str(raw_text).strip()
        if not cleaned_text:
            return TranscriptionResult(error=_UNINTELLIGIBLE_AUDIO_MESSAGE)
        return TranscriptionResult(text=cleaned_text)


class TerminalKeyPoller:
    def __init__(self) -> None:
        self._stdin_fd: int | None = None
        self._old_settings: Any = None

    def __enter__(self) -> TerminalKeyPoller:
        if termios is not None and tty is not None and sys.stdin.isatty():
            try:
                stdin_fd = sys.stdin.fileno()
                self._old_settings = termios.tcgetattr(stdin_fd)
                tty.setcbreak(stdin_fd)
                self._stdin_fd = stdin_fd
            except Exception:
                self._stdin_fd = None
                self._old_settings = None
        return self

    def __exit__(self, _exc_type: Any, _exc_value: Any, _traceback: Any) -> None:
        if (
            self._stdin_fd is not None
            and self._old_settings is not None
            and termios is not None
        ):
            try:
                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
        self._stdin_fd = None
        self._old_settings = None

    def poll(self, timeout: float) -> str | None:
        if self._stdin_fd is None:
            line = sys.stdin.readline()
            return "cancel" if line == "" else "enter"

        readable_fds, _, _ = select.select([self._stdin_fd], [], [], timeout)
        if not readable_fds:
            return None
        pressed_byte = os.read(self._stdin_fd, 1)
        if pressed_byte in (b"\r", b"\n"):
            return "enter"
        if pressed_byte == b"\x03":
            return "cancel"
        if pressed_byte == b"\x1b":
            extra_fds, _, _ = select.select([self._stdin_fd], [], [], 0.01)
            if extra_fds:
                os.read(self._stdin_fd, 32)
                return None
            return "cancel"
        return None


def capture_until_key(
    recorder: MicrophoneRecorder,
    poller: Any,
    *,
    on_tick: Callable[[float, float], None] | None = None,
    poll_interval: float = 0.06,
) -> AudioCaptureResult:
    capture_error = recorder.start()
    if capture_error is not None:
        return AudioCaptureResult(
            pcm_bytes=b"",
            sample_rate=recorder.sample_rate,
            duration_seconds=0.0,
            error=capture_error,
        )
    try:
        with poller:
            while True:
                if on_tick is not None:
                    on_tick(recorder.current_level, recorder.elapsed_seconds)
                action = poller.poll(poll_interval)
                if action == "enter":
                    return recorder.stop()
                if action == "cancel":
                    return recorder.cancel()
    except KeyboardInterrupt:
        return recorder.cancel()
